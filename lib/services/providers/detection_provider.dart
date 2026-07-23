import 'dart:async';
import 'dart:ui';
import 'package:flutter/foundation.dart';
import '../../models/detection.dart';
import '../../services/detection_service.dart';

enum CollisionSeverity { critical, medium, low, none }

enum NavigationZone { left, slightLeft, center, slightRight, right }

class DetectedObjectState {
  final String label;
  final double confidence;
  final Rect bbox;
  final double distanceMeters;
  final NavigationZone zone;
  final CollisionSeverity severity;
  final DateTime detectedAt;
  final int trackId;

  DetectedObjectState({
    required this.label,
    required this.confidence,
    required this.bbox,
    required this.distanceMeters,
    required this.zone,
    required this.severity,
    required this.detectedAt,
    this.trackId = 0,
  });
}

class NavigationGuidance {
  final String message;
  final bool pathClear;
  final NavigationZone? clearestDirection;
  final CollisionSeverity highestSeverity;
  final String collisionLabel;

  NavigationGuidance({
    required this.message,
    required this.pathClear,
    this.clearestDirection,
    required this.highestSeverity,
    this.collisionLabel = '',
  });
}

class _TrackedObject {
  int id;
  String label;
  Rect bbox;
  double distanceMeters;
  NavigationZone zone;
  DateTime lastSeen;
  DateTime firstAnnounced;
  double lastAnnouncedDistance = 0.0;
  bool announced = false;

  _TrackedObject({
    required this.id,
    required this.label,
    required this.bbox,
    required this.distanceMeters,
    required this.zone,
    required this.lastSeen,
    DateTime? firstAnnounced,
  })  : firstAnnounced = firstAnnounced ?? DateTime.now();
}

class DetectionProvider extends ChangeNotifier {
  final DetectionService _detectionService = DetectionService();

  DetectionResult? _lastDetection;
  List<DetectionResult> _detectionHistory = [];
  bool _isDetecting = false;
  bool _isLoadingHistory = false;
  String? _error;
  int _currentPage = 1;
  int _totalDetections = 0;

  bool _isLiveDetectionActive = false;
  List<DetectedObjectState> _currentDetections = [];
  double _inferenceTimeMs = 0;
  double _currentFps = 0;
  Timer? _fpsTimer;
  int _frameCount = 0;

  NavigationGuidance _navigationGuidance = NavigationGuidance(
    message: '',
    pathClear: true,
    highestSeverity: CollisionSeverity.none,
  );

  // Voice suppression state
  String _lastSpokenMessage = '';
  DateTime _lastAnnouncementTime = DateTime(0);
  String _lastNavigationDirection = '';
  bool _pathClearAnnounced = false;
  String? _pendingNavigationMessage;
  bool _isSpeakingObject = false;
  bool _isSpeakingNavigation = false;

  static const _minAnnouncementInterval = Duration(seconds: 3);
  static const _objectReAnnounceDistanceThreshold = 0.5;
  static const _objectReAnnounceTimeThreshold = Duration(seconds: 8);
  static const _objectDisappearTimeout = Duration(seconds: 2);

  // Frame rate control
  static const _minFrameInterval = Duration(milliseconds: 200);
  DateTime _lastFrameTime = DateTime(0);

  // Spatial tracking for bounding boxes
  final Map<int, _TrackedObject> _trackedObjects = {};
  int _nextTrackId = 0;
  static const _maxCenterDistanceForMatch = 0.15;

  // Distance calibration
  static const _focalLengthPx = 700.0;
  static const _referenceWidths = <String, double>{
    'person': 0.5,
    'car': 1.8,
    'truck': 2.2,
    'bus': 2.5,
    'bicycle': 0.6,
    'motorcycle': 0.8,
    'motorbike': 0.8,
    'dog': 0.4,
    'cat': 0.25,
    'chair': 0.45,
    'bottle': 0.08,
    'cup': 0.08,
    'tv': 0.8,
    'tvmonitor': 0.8,
    'laptop': 0.35,
    'cell phone': 0.07,
    'potted plant': 0.3,
    'pottedplant': 0.3,
    'dining table': 1.2,
    'diningtable': 1.2,
    'couch': 1.5,
    'sofa': 1.5,
    'bed': 1.5,
    'toilet': 0.4,
    'sink': 0.5,
    'aeroplane': 3.0,
    'boat': 2.0,
    'train': 3.0,
    'bird': 0.3,
    'cow': 1.2,
    'horse': 1.2,
    'sheep': 0.8,
    'stop sign': 0.8,
    'traffic light': 0.3,
  };
  static const _defaultReferenceWidth = 0.4;

  DetectionResult? get lastDetection => _lastDetection;
  List<DetectionResult> get detectionHistory => _detectionHistory;
  bool get isDetecting => _isDetecting;
  bool get isLoadingHistory => _isLoadingHistory;
  String? get error => _error;
  int get totalDetections => _totalDetections;
  bool get isLiveDetectionActive => _isLiveDetectionActive;
  List<DetectedObjectState> get currentDetections => _currentDetections;
  double get inferenceTimeMs => _inferenceTimeMs;
  double get currentFps => _currentFps;
  NavigationGuidance get navigationGuidance => _navigationGuidance;
  bool get isSpeakingObject => _isSpeakingObject;
  bool get isSpeakingNavigation => _isSpeakingNavigation;

  void startLiveDetection() {
    debugPrint('[Detection] Starting live detection');
    _isLiveDetectionActive = true;
    _frameCount = 0;
    _lastFrameTime = DateTime(0);
    _trackedObjects.clear();
    _lastNavigationDirection = '';
    _lastSpokenMessage = '';
    _pathClearAnnounced = false;
    _pendingNavigationMessage = null;
    _lastAnnouncementTime = DateTime(0);
    _isSpeakingObject = false;
    _isSpeakingNavigation = false;
    _fpsTimer?.cancel();
    _fpsTimer = Timer.periodic(const Duration(seconds: 1), (_) {
      _currentFps = _frameCount.toDouble();
      _frameCount = 0;
      notifyListeners();
    });
    notifyListeners();
  }

  void stopLiveDetection() {
    debugPrint('[Detection] Stopping live detection');
    _isLiveDetectionActive = false;
    _currentDetections = [];
    _navigationGuidance = NavigationGuidance(
      message: '',
      pathClear: true,
      highestSeverity: CollisionSeverity.none,
    );
    _fpsTimer?.cancel();
    _fpsTimer = null;
    _trackedObjects.clear();
    _pathClearAnnounced = false;
    _pendingNavigationMessage = null;
    _isSpeakingObject = false;
    _isSpeakingNavigation = false;
    notifyListeners();
  }

  bool shouldProcessFrame() {
    if (!_isLiveDetectionActive || _isDetecting) return false;
    final now = DateTime.now();
    if (now.difference(_lastFrameTime) < _minFrameInterval) return false;
    _lastFrameTime = now;
    return true;
  }

  int _imageWidth = 640;

  void updateImageDimensions(int width, int height) {
    _imageWidth = width;
  }

  void processFrame(Uint8List imageBytes, {String fileName = 'frame'}) {
    _processFrameLive(imageBytes, fileName: fileName);
  }

  Future<void> _processFrameLive(Uint8List imageBytes, {String fileName = 'frame'}) async {
    if (_isDetecting) return;
    _isDetecting = true;
    final stopwatch = Stopwatch()..start();

    try {
      final result = await _detectionService.detectObjectsLive(
        imageBytes,
        fileName: fileName,
      ).timeout(const Duration(seconds: 8));
      stopwatch.stop();

      _inferenceTimeMs = stopwatch.elapsedMilliseconds.toDouble();
      _frameCount++;

      _currentDetections = _processDetectionResult(result);
      _navigationGuidance = _computeNavigationGuidance();
      notifyListeners();
    } catch (e) {
      debugPrint('[Detection] Backend error: $e');
    } finally {
      _isDetecting = false;
    }
  }

  List<DetectedObjectState> _processDetectionResult(DetectionResult result) {
    final now = DateTime.now();
    final processed = <DetectedObjectState>[];
    final matchedTrackIds = <int>{};

    for (final obj in result.objectsDetected) {
      if (obj.bbox.length < 4) continue;

      final rawBbox = Rect.fromLTRB(
        obj.bbox[0],
        obj.bbox[1],
        obj.bbox[2],
        obj.bbox[3],
      );

      final distance = _estimateDistance(obj.label, rawBbox);
      final zone = _classifyZone(rawBbox);
      final severity = _classifySeverity(distance, zone);

      final trackId = _matchOrCreateTrack(obj.label, rawBbox, distance, zone, now);
      matchedTrackIds.add(trackId);

      final tracked = _trackedObjects[trackId]!;
      final smoothed = _smoothBbox(trackId, rawBbox);

      processed.add(DetectedObjectState(
        label: obj.label,
        confidence: obj.confidence,
        bbox: smoothed,
        distanceMeters: tracked.distanceMeters,
        zone: tracked.zone,
        severity: severity,
        detectedAt: now,
        trackId: trackId,
      ));
    }

    // Prune tracks that haven't been seen recently
    _trackedObjects.removeWhere((id, track) {
      if (matchedTrackIds.contains(id)) return false;
      return now.difference(track.lastSeen) > _objectDisappearTimeout;
    });

    return processed;
  }

  int _matchOrCreateTrack(String label, Rect bbox, double distance, NavigationZone zone, DateTime now) {
    final centerNorm = _normalizedCenter(bbox);

    // Try to match to an existing track with the same label
    int? bestMatchId;
    double bestDist = _maxCenterDistanceForMatch;

    for (final entry in _trackedObjects.entries) {
      final track = entry.value;
      if (track.label != label) continue;
      final trackCenter = _normalizedCenter(track.bbox);
      final centerDist = (centerNorm - trackCenter).abs();
      if (centerDist < bestDist) {
        bestDist = centerDist;
        bestMatchId = entry.key;
      }
    }

    if (bestMatchId != null) {
      final track = _trackedObjects[bestMatchId]!;
      track.bbox = bbox;
      track.distanceMeters = distance;
      track.zone = zone;
      track.lastSeen = now;
      return bestMatchId;
    }

    // Create new track
    final id = _nextTrackId++;
    _trackedObjects[id] = _TrackedObject(
      id: id,
      label: label,
      bbox: bbox,
      distanceMeters: distance,
      zone: zone,
      lastSeen: now,
    );
    return id;
  }

  double _normalizedCenter(Rect bbox) {
    final centerX = (bbox.left + bbox.right) / 2;
    return centerX / _imageWidth;
  }

  Rect _smoothBbox(int trackId, Rect newBbox) {
    final track = _trackedObjects[trackId];
    if (track == null) return newBbox;

    const alpha = 0.6;
    final prev = track.bbox;
    final smoothed = Rect.fromLTRB(
      prev.left * (1 - alpha) + newBbox.left * alpha,
      prev.top * (1 - alpha) + newBbox.top * alpha,
      prev.right * (1 - alpha) + newBbox.right * alpha,
      prev.bottom * (1 - alpha) + newBbox.bottom * alpha,
    );
    track.bbox = smoothed;
    return smoothed;
  }

  double _estimateDistance(String label, Rect bbox) {
    final bboxWidth = bbox.width;
    if (bboxWidth <= 0) return 10.0;

    final refWidth = _referenceWidths[label] ?? _defaultReferenceWidth;
    final scaledFocal = _focalLengthPx * (_imageWidth / 640.0);
    final distance = (refWidth * scaledFocal) / bboxWidth;
    return distance.clamp(0.3, 20.0);
  }

  NavigationZone _classifyZone(Rect bbox) {
    final centerX = (bbox.left + bbox.right) / 2;
    final normalizedX = centerX / _imageWidth;

    if (normalizedX < 0.2) return NavigationZone.left;
    if (normalizedX < 0.4) return NavigationZone.slightLeft;
    if (normalizedX < 0.6) return NavigationZone.center;
    if (normalizedX < 0.8) return NavigationZone.slightRight;
    return NavigationZone.right;
  }

  CollisionSeverity _classifySeverity(double distance, NavigationZone zone) {
    if (zone != NavigationZone.center &&
        zone != NavigationZone.slightLeft &&
        zone != NavigationZone.slightRight) {
      return CollisionSeverity.none;
    }

    if (distance < 1.0) return CollisionSeverity.critical;
    if (distance < 3.0) return CollisionSeverity.medium;
    return CollisionSeverity.low;
  }

  NavigationGuidance _computeNavigationGuidance() {
    if (_currentDetections.isEmpty) {
      return NavigationGuidance(
        message: '',
        pathClear: true,
        highestSeverity: CollisionSeverity.none,
      );
    }

    final zoneOccupancy = <NavigationZone, List<DetectedObjectState>>{};
    for (final d in _currentDetections) {
      zoneOccupancy.putIfAbsent(d.zone, () => []).add(d);
    }

    final centerBlocked =
        (zoneOccupancy[NavigationZone.center]?.isNotEmpty == true) ||
            ((zoneOccupancy[NavigationZone.slightLeft]?.isNotEmpty == true) &&
                (zoneOccupancy[NavigationZone.slightRight]?.isNotEmpty == true));

    CollisionSeverity highest = CollisionSeverity.none;
    String collisionLabel = '';
    for (final d in _currentDetections) {
      if (d.severity.index > highest.index) {
        highest = d.severity;
        collisionLabel = d.label;
      }
    }

    if (!centerBlocked) {
      return NavigationGuidance(
        message: '',
        pathClear: true,
        highestSeverity: highest,
        collisionLabel: collisionLabel,
      );
    }

    final leftCount = (zoneOccupancy[NavigationZone.left]?.length ?? 0) +
        (zoneOccupancy[NavigationZone.slightLeft]?.length ?? 0);
    final rightCount = (zoneOccupancy[NavigationZone.right]?.length ?? 0) +
        (zoneOccupancy[NavigationZone.slightRight]?.length ?? 0);

    NavigationZone? clearest;
    String message;

    if (leftCount == 0 && rightCount > 0) {
      clearest = NavigationZone.left;
      message = 'Move left';
    } else if (rightCount == 0 && leftCount > 0) {
      clearest = NavigationZone.right;
      message = 'Move right';
    } else if (leftCount <= rightCount) {
      clearest = NavigationZone.slightLeft;
      message = 'Move slightly left';
    } else {
      clearest = NavigationZone.slightRight;
      message = 'Move slightly right';
    }

    if (highest == CollisionSeverity.critical) {
      message = 'Stop. $collisionLabel ahead. $message';
    }

    return NavigationGuidance(
      message: message,
      pathClear: false,
      clearestDirection: clearest,
      highestSeverity: highest,
      collisionLabel: collisionLabel,
    );
  }

  String? evaluateVoiceAnnouncement() {
    if (!_isLiveDetectionActive) return null;

    final now = DateTime.now();

    // Deliver pending navigation message after object announcement completes
    if (_pendingNavigationMessage != null && !_isSpeakingObject) {
      final navMsg = _pendingNavigationMessage!;
      _pendingNavigationMessage = null;
      _isSpeakingNavigation = true;
      _announce(now, navMsg);
      debugPrint('[Detection] VOICE (navigation follow-up): $navMsg');
      return navMsg;
    }

    // When no detections: announce path clear once after detections cleared
    if (_currentDetections.isEmpty) {
      if (_pathClearAnnounced) return null;
      if (now.difference(_lastAnnouncementTime) < _minAnnouncementInterval) {
        return null;
      }
      _pathClearAnnounced = true;
      _lastNavigationDirection = 'clear';
      _announce(now, 'Path clear');
      return 'Path clear';
    }

    // We have detections — reset path clear flag
    _pathClearAnnounced = false;

    // Throttle all announcements
    if (now.difference(_lastAnnouncementTime) < _minAnnouncementInterval) {
      return null;
    }

    // Critical collision — highest priority
    if (_navigationGuidance.highestSeverity == CollisionSeverity.critical) {
      final closestCritical = _currentDetections
          .where((d) => d.severity == CollisionSeverity.critical)
          .toList()
        ..sort((a, b) => a.distanceMeters.compareTo(b.distanceMeters));

      if (closestCritical.isNotEmpty) {
        final d = closestCritical.first;
        final key = d.trackId;
        final tracked = _trackedObjects[key];

        if (tracked != null && _shouldAnnounceObject(tracked, now)) {
          final distText = d.distanceMeters.toStringAsFixed(1);
          final objMsg =
              'A ${d.label} was detected at a distance of $distText meters.';
          final navMsg = _objectToNavigationGuidance(d.zone);
          _pendingNavigationMessage = navMsg;
          _isSpeakingObject = true;
          _announceObject(key, now, objMsg, d.distanceMeters);
          debugPrint('[Detection] VOICE (critical object): $objMsg');
          return objMsg;
        }
      }

      // Fallback: use existing navigation message
      final msg = _navigationGuidance.message;
      if (msg.isNotEmpty && msg != _lastSpokenMessage) {
        _announce(now, msg);
        debugPrint('[Detection] VOICE (critical): $msg');
        return msg;
      }
    }

    // New object announcement with distance + navigation follow-up
    for (final d in _currentDetections) {
      if (d.confidence < 0.4) continue;
      final key = d.trackId;
      final tracked = _trackedObjects[key];

      if (tracked != null && _shouldAnnounceObject(tracked, now)) {
        final distText = d.distanceMeters.toStringAsFixed(1);
        final objMsg =
            'A ${d.label} was detected at a distance of $distText meters.';
        final navMsg = _objectToNavigationGuidance(d.zone);
        _pendingNavigationMessage = navMsg;
        _isSpeakingObject = true;
        _announceObject(key, now, objMsg, d.distanceMeters);
        debugPrint('[Detection] VOICE (new object): $objMsg');
        return objMsg;
      }
    }

    // Navigation direction change
    if (!_navigationGuidance.pathClear &&
        _navigationGuidance.message.isNotEmpty &&
        _navigationGuidance.message != _lastNavigationDirection) {
      _lastNavigationDirection = _navigationGuidance.message;
      if (now.difference(_lastAnnouncementTime) > const Duration(seconds: 5)) {
        _announce(now, _navigationGuidance.message);
        debugPrint('[Detection] VOICE (nav change): ${_navigationGuidance.message}');
        return _navigationGuidance.message;
      }
    }

    return null;
  }

  bool _shouldAnnounceObject(_TrackedObject track, DateTime now) {
    final timeSinceFirstSeen = now.difference(track.lastSeen);
    if (timeSinceFirstSeen < _objectDisappearTimeout && track.announced) {
      final distChange = (track.distanceMeters - track.lastAnnouncedDistance).abs();
      if (distChange < _objectReAnnounceDistanceThreshold) return false;
      if (now.difference(track.firstAnnounced) < _objectReAnnounceTimeThreshold) {
        return false;
      }
    }
    return true;
  }

  void _announceObject(int trackId, DateTime now, String message, double distance) {
    _lastSpokenMessage = message;
    _lastAnnouncementTime = now;
    final tracked = _trackedObjects[trackId];
    if (tracked != null) {
      tracked.announced = true;
      tracked.firstAnnounced = now;
      tracked.lastAnnouncedDistance = distance;
    }
  }

  void _announce(DateTime now, String message) {
    _lastSpokenMessage = message;
    _lastAnnouncementTime = now;
  }

  void onObjectSpeechComplete() {
    _isSpeakingObject = false;
  }

  void onNavigationSpeechComplete() {
    _isSpeakingNavigation = false;
  }

  String _objectToNavigationGuidance(NavigationZone zone) {
    switch (zone) {
      case NavigationZone.left:
      case NavigationZone.slightLeft:
        return 'Turn slightly right to avoid collision.';
      case NavigationZone.right:
      case NavigationZone.slightRight:
        return 'Turn slightly left to avoid collision.';
      case NavigationZone.center:
        return 'Obstacle ahead. Move carefully.';
    }
  }

  // Legacy single-shot detection
  Future<bool> detectObjects(Uint8List imageBytes, {String fileName = 'image'}) async {
    _isDetecting = true;
    _error = null;
    notifyListeners();

    try {
      _lastDetection = await _detectionService.detectObjects(imageBytes, fileName: fileName);
      _isDetecting = false;
      notifyListeners();
      return true;
    } catch (e) {
      _error = e.toString();
      _isDetecting = false;
      notifyListeners();
      return false;
    }
  }

  Future<void> loadDetectionHistory({int page = 1}) async {
    _isLoadingHistory = true;
    _error = null;
    notifyListeners();

    try {
      final result = await _detectionService.getDetectionHistory(page: page);

      if (page == 1) {
        _detectionHistory = result.detections;
      } else {
        _detectionHistory.addAll(result.detections);
      }

      _currentPage = page;
      _totalDetections = result.total;
      _isLoadingHistory = false;
      notifyListeners();
    } catch (e) {
      _error = e.toString();
      _isLoadingHistory = false;
      notifyListeners();
    }
  }

  Future<void> loadMoreHistory() async {
    if (_isLoadingHistory) return;

    final totalPages = (_totalDetections / 10).ceil();
    if (_currentPage < totalPages) {
      await loadDetectionHistory(page: _currentPage + 1);
    }
  }

  Future<bool> deleteDetection(int id) async {
    try {
      await _detectionService.deleteDetection(id);
      _detectionHistory.removeWhere((d) => d.id == id);
      _totalDetections--;
      notifyListeners();
      return true;
    } catch (e) {
      _error = e.toString();
      notifyListeners();
      return false;
    }
  }

  void clearLastDetection() {
    _lastDetection = null;
    notifyListeners();
  }

  void clearError() {
    _error = null;
    notifyListeners();
  }

  @override
  void dispose() {
    debugPrint('[Detection] Provider disposed');
    _fpsTimer?.cancel();
    _trackedObjects.clear();
    super.dispose();
  }
}
