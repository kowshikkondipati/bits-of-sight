import 'dart:async';
import 'package:flutter/material.dart';
import 'package:flutter/foundation.dart';
import 'package:camera/camera.dart';
import 'package:provider/provider.dart';
import 'package:permission_handler/permission_handler.dart';
import 'package:image/image.dart' as img;
import '../../services/providers/detection_provider.dart';
import '../../services/providers/settings_provider.dart';
import '../../services/speech_service.dart';
import '../../services/web_camera_service.dart';
import '../../widgets/bounding_box_painter.dart';

Uint8List _convertYuvToJpeg(CameraImage image) {
  final width = image.width;
  final height = image.height;

  if (image.planes.length < 3) return Uint8List(0);

  final yPlane = image.planes[0].bytes;
  final uPlane = image.planes[1].bytes;
  final vPlane = image.planes[2].bytes;

  final yRowStride = image.planes[0].bytesPerRow;
  final uvRowStride = image.planes[1].bytesPerRow;
  final uvPixelStride = image.planes[1].bytesPerPixel ?? 1;

  final rgbImage = img.Image(width: width, height: height);

  for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
      final yIndex = y * yRowStride + x;
      final uvIndex = (y ~/ 2) * uvRowStride + (x ~/ 2) * uvPixelStride;

      if (yIndex >= yPlane.length ||
          uvIndex >= uPlane.length ||
          uvIndex >= vPlane.length) {
        continue;
      }

      final yVal = yPlane[yIndex];
      final uVal = uPlane[uvIndex];
      final vVal = vPlane[uvIndex];

      int r = (yVal + 1.402 * (vVal - 128)).round().clamp(0, 255);
      int g = (yVal - 0.344136 * (uVal - 128) - 0.714136 * (vVal - 128))
          .round()
          .clamp(0, 255);
      int b = (yVal + 1.772 * (uVal - 128)).round().clamp(0, 255);

      rgbImage.setPixelRgba(x, y, r, g, b, 255);
    }
  }

  final jpegBytes = img.encodeJpg(rgbImage, quality: 75);
  return Uint8List.fromList(jpegBytes);
}

class DetectionScreen extends StatefulWidget {
  const DetectionScreen({super.key});

  @override
  State<DetectionScreen> createState() => _DetectionScreenState();
}

class _DetectionScreenState extends State<DetectionScreen>
    with WidgetsBindingObserver {
  // Native camera (non-web)
  CameraController? _cameraController;
  List<CameraDescription> _cameras = [];
  int _currentCameraIndex = 0;

  // Web camera
  WebCameraService? _webCameraService;
  String? _webViewType;
  int _webVideoWidth = 640;
  int _webVideoHeight = 480;

  bool _isCameraInitialized = false;
  bool _isPermissionGranted = false;
  bool _isStreamActive = false;
  bool _isProcessingNativeFrame = false;

  final SpeechService _speechService = SpeechService();
  Timer? _voiceTimer;

  bool get _isWeb => kIsWeb;

  DetectionProvider? _detectionProvider;
  SettingsProvider? _settingsProvider;

  @override
  void initState() {
    super.initState();
    debugPrint('[DetectionScreen] initState (web: $_isWeb)');
    WidgetsBinding.instance.addObserver(this);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      _detectionProvider = context.read<DetectionProvider>();
      _settingsProvider = context.read<SettingsProvider>();
      _initialize();
    });
  }

  @override
  void dispose() {
    debugPrint('[DetectionScreen] dispose');
    WidgetsBinding.instance.removeObserver(this);
    _voiceTimer?.cancel();
    _voiceTimer = null;
    _detectionProvider?.stopLiveDetection();
    if (_isWeb) {
      _webCameraService?.stopCapturing();
      _webCameraService?.dispose();
      _webCameraService = null;
    } else if (_isStreamActive && _cameraController != null) {
      try {
        _cameraController!.stopImageStream();
      } catch (_) {}
      _isStreamActive = false;
      _cameraController?.dispose();
      _cameraController = null;
    }
    try {
      _speechService.stop();
    } catch (_) {}
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (_isWeb) return;
    debugPrint('[DetectionScreen] Lifecycle: $state');
    if (state == AppLifecycleState.inactive ||
        state == AppLifecycleState.paused) {
      _stopDetection();
      _safeDisposeCamera();
    } else if (state == AppLifecycleState.resumed) {
      _reinitializeCamera();
    }
  }

  void _safeDisposeCamera() {
    try {
      _cameraController?.dispose();
    } catch (e) {
      debugPrint('[DetectionScreen] Camera dispose error: $e');
    }
    _cameraController = null;
    _isCameraInitialized = false;
    _isStreamActive = false;
    _isProcessingNativeFrame = false;
  }

  Future<void> _initialize() async {
    debugPrint('[DetectionScreen] Initializing...');
    if (_isWeb) {
      await _initializeWebCamera();
    } else {
      await _requestPermissions();
      if (_isPermissionGranted) {
        await _initializeNativeCamera();
      }
    }
    if (_isCameraInitialized) {
      _startDetection();
    }
  }

  // ==================== WEB CAMERA ====================

  Future<void> _initializeWebCamera() async {
    debugPrint('[DetectionScreen] Initializing web camera...');
    try {
      _isPermissionGranted = true;
      _webCameraService = createWebCameraService();

      final success =
          await _webCameraService!.initialize(facingEnvironment: true);
      if (!success) {
        if (mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(
              content: Text(
                'Failed to access camera. Please allow camera access.',
              ),
            ),
          );
        }
        return;
      }

      _webViewType = _webCameraService!.registerVideoView();
      _webVideoWidth = _webCameraService!.frameWidth;
      _webVideoHeight = _webCameraService!.frameHeight;

      _webCameraService!.onFrameCaptured = (jpegBytes, width, height) {
        if (!mounted) return;
        final provider = _detectionProvider;
        if (provider == null || !provider.isLiveDetectionActive) return;
        if (!provider.shouldProcessFrame()) return;
        provider.updateImageDimensions(width, height);
        provider.processFrame(jpegBytes, fileName: 'live_frame');
      };

      if (mounted) {
        setState(() {
          _isCameraInitialized = true;
          _isPermissionGranted = true;
        });
      }
      debugPrint('[DetectionScreen] Web camera initialized');
    } catch (e) {
      debugPrint('[DetectionScreen] Web camera error: $e');
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Camera error: $e')),
        );
      }
    }
  }

  // ==================== NATIVE CAMERA ====================

  Future<void> _requestPermissions() async {
    if (_isWeb) {
      _isPermissionGranted = true;
      return;
    }

    debugPrint('[DetectionScreen] Requesting camera permission...');
    var status = await Permission.camera.status;
    debugPrint('[DetectionScreen] Current permission status: $status');

    if (status.isGranted || status.isLimited) {
      _isPermissionGranted = true;
      return;
    }

    if (status.isPermanentlyDenied) {
      if (mounted) {
        _showPermissionPermanentlyDeniedDialog();
      }
      return;
    }

    status = await Permission.camera.request();
    _isPermissionGranted = status.isGranted || status.isLimited;

    if (!_isPermissionGranted && mounted) {
      if (status.isPermanentlyDenied) {
        _showPermissionPermanentlyDeniedDialog();
      } else {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Camera permission is required for object detection'),
            duration: Duration(seconds: 3),
          ),
        );
      }
    }
  }

  void _showPermissionPermanentlyDeniedDialog() {
    showDialog(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Camera Permission Required'),
        content: const Text(
          'Camera permission has been permanently denied. '
          'Please enable it in app settings to use object detection.',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(),
            child: const Text('Cancel'),
          ),
          TextButton(
            onPressed: () async {
              Navigator.of(context).pop();
              await openAppSettings();
            },
            child: const Text('Open Settings'),
          ),
        ],
      ),
    );
  }

  Future<void> _initializeNativeCamera() async {
    debugPrint('[DetectionScreen] Initializing native camera...');
    try {
      _cameras = await availableCameras();
      debugPrint('[DetectionScreen] Found ${_cameras.length} cameras');

      if (_cameras.isEmpty) {
        if (mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(content: Text('No cameras available')),
          );
        }
        return;
      }

      final rearCamera = _cameras.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.back,
        orElse: () => _cameras.first,
      );
      _currentCameraIndex = _cameras.indexOf(rearCamera);

      _cameraController = CameraController(
        rearCamera,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.yuv420,
      );

      await _cameraController!.initialize();

      if (!mounted) return;

      debugPrint(
        '[DetectionScreen] Camera initialized: ${_cameraController!.value.previewSize}',
      );
      setState(() {
        _isCameraInitialized = true;
      });
    } catch (e) {
      debugPrint('[DetectionScreen] Camera initialization error: $e');
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Camera error: $e')),
        );
      }
    }
  }

  Future<void> _reinitializeCamera() async {
    if (_isWeb) return;
    debugPrint('[DetectionScreen] Reinitializing camera after resume...');
    if (!_isPermissionGranted) {
      await _requestPermissions();
    }
    if (_isPermissionGranted && mounted) {
      await _initializeNativeCamera();
      if (_isCameraInitialized && mounted) {
        _startDetection();
      }
    }
  }

  // ==================== DETECTION CONTROL ====================

  void _startDetection() {
    if (_isWeb) {
      _startWebDetection();
    } else {
      _startNativeDetection();
    }
  }

  void _startWebDetection() {
    if (_webCameraService == null || !_webCameraService!.isInitialized) {
      debugPrint(
        '[DetectionScreen] Cannot start web detection: camera not ready',
      );
      return;
    }
    if (_isStreamActive) return;

    final provider = _detectionProvider;
    if (provider == null) return;
    provider.startLiveDetection();

    _webCameraService!.startCapturing(
      interval: const Duration(milliseconds: 200),
    );
    _isStreamActive = true;

    _startVoiceGuidance();
    setState(() {});
    debugPrint('[DetectionScreen] Web detection started');
  }

  void _startNativeDetection() {
    if (_cameraController == null || !_cameraController!.value.isInitialized) {
      return;
    }
    if (_isStreamActive) return;

    final provider = _detectionProvider;
    if (provider == null) return;
    provider.startLiveDetection();

    try {
      _cameraController!.startImageStream((CameraImage image) {
        if (!provider.isLiveDetectionActive) return;
        if (_isProcessingNativeFrame) return;
        if (!provider.shouldProcessFrame()) return;
        _isProcessingNativeFrame = true;
        _processFrameAsync(image);
      });
      _isStreamActive = true;
    } catch (e) {
      debugPrint('[DetectionScreen] Failed to start image stream: $e');
    }

    _startVoiceGuidance();
    setState(() {});
  }

  void _stopDetection() {
    debugPrint('[DetectionScreen] Stopping detection');
    _voiceTimer?.cancel();
    _voiceTimer = null;
    _isProcessingNativeFrame = false;

    _detectionProvider?.stopLiveDetection();

    if (_isWeb) {
      _webCameraService?.stopCapturing();
    } else if (_isStreamActive && _cameraController != null) {
      try {
        _cameraController!.stopImageStream();
        _isStreamActive = false;
      } catch (e) {
        debugPrint('[DetectionScreen] Stop image stream error: $e');
      }
    }

    _isStreamActive = false;

    try {
      _speechService.stop();
    } catch (e) {
      debugPrint('[DetectionScreen] Speech stop error: $e');
    }

    if (mounted) {
      setState(() {});
    }
  }

  Future<void> _processFrameAsync(CameraImage image) async {
    try {
      final jpegBytes = await compute(_convertYuvToJpeg, image);
      if (jpegBytes.isEmpty) return;
      if (!mounted) return;

      final provider = _detectionProvider;
      if (provider == null) return;
      provider.updateImageDimensions(image.width, image.height);
      provider.processFrame(jpegBytes, fileName: 'live_frame');
    } catch (e) {
      debugPrint('[DetectionScreen] Frame processing error: $e');
    } finally {
      _isProcessingNativeFrame = false;
    }
  }

  // ==================== VOICE GUIDANCE ====================

  void _startVoiceGuidance() {
    _voiceTimer?.cancel();
    _voiceTimer = Timer.periodic(const Duration(milliseconds: 1000), (_) {
      _checkAndAnnounce();
    });
  }

  void _checkAndAnnounce() {
    if (!mounted) return;

    final settings = _settingsProvider;
    if (settings == null || !settings.voiceGuidance) return;

    final provider = _detectionProvider;
    if (provider == null) return;
    final announcement = provider.evaluateVoiceAnnouncement();
    if (announcement != null && announcement.isNotEmpty) {
      debugPrint('[DetectionScreen] Speaking: $announcement');

      final isObjectAnnouncement = announcement.startsWith('A ') &&
          announcement.contains('was detected');

      _speechService.speak(
        announcement,
        onComplete: () {
          if (!mounted) return;
          if (isObjectAnnouncement) {
            provider.onObjectSpeechComplete();
          } else {
            provider.onNavigationSpeechComplete();
          }
        },
      );
    }
  }

  void _switchCamera() async {
    if (_isWeb || _cameras.length < 2) return;

    debugPrint('[DetectionScreen] Switching camera');
    _stopDetection();
    _safeDisposeCamera();

    _currentCameraIndex = (_currentCameraIndex + 1) % _cameras.length;
    await _initializeNativeCamera();

    if (_isPermissionGranted && _isCameraInitialized) {
      _startDetection();
    }
  }

  // ==================== BUILD ====================

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: Stack(
        children: [
          _buildCameraPreview(),
          _buildBoundingBoxOverlay(),
          _buildTopBar(),
          _buildCollisionWarning(),
          _buildBottomInfo(),
        ],
      ),
    );
  }

  Widget _buildCameraPreview() {
    if (!_isCameraInitialized) {
      return Container(
        color: Colors.black,
        child: Center(
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              if (!_isPermissionGranted)
                const Icon(Icons.videocam_off, size: 80, color: Colors.white38)
              else
                const CircularProgressIndicator(color: Colors.white54),
              const SizedBox(height: 16),
              Text(
                !_isPermissionGranted
                    ? 'Camera permission required'
                    : 'Initializing camera...',
                style: const TextStyle(color: Colors.white54, fontSize: 16),
              ),
            ],
          ),
        ),
      );
    }

    if (_isWeb) {
      return _buildWebCameraPreview();
    }

    return _buildNativeCameraPreview();
  }

  Widget _buildWebCameraPreview() {
    if (_webViewType == null) return const SizedBox.shrink();

    return Positioned.fill(
      child: HtmlElementView(viewType: _webViewType!),
    );
  }

  Widget _buildNativeCameraPreview() {
    if (_cameraController == null) return const SizedBox.shrink();

    return Positioned.fill(
      child: Center(
        child: AspectRatio(
          aspectRatio: _cameraController!.value.aspectRatio,
          child: CameraPreview(_cameraController!),
        ),
      ),
    );
  }

  Size _getPreviewSize() {
    if (_isWeb) {
      return Size(_webVideoWidth.toDouble(), _webVideoHeight.toDouble());
    }
    return _cameraController?.value.previewSize ?? Size.zero;
  }

  Widget _buildBoundingBoxOverlay() {
    return Consumer<DetectionProvider>(
      builder: (context, provider, _) {
        if (provider.currentDetections.isEmpty || !_isCameraInitialized) {
          return const SizedBox.shrink();
        }

        final settings = context.read<SettingsProvider>();

        return Positioned.fill(
          child: LayoutBuilder(
            builder: (context, constraints) {
              return CustomPaint(
                painter: BoundingBoxPainter(
                  detections: provider.currentDetections,
                  screenSize: Size(constraints.maxWidth, constraints.maxHeight),
                  previewSize: _getPreviewSize(),
                  confidenceThreshold: settings.detectionConfidence,
                  navigationGuidance: provider.navigationGuidance,
                  isWebCamera: _isWeb,
                ),
              );
            },
          ),
        );
      },
    );
  }

  Widget _buildCollisionWarning() {
    return Consumer<DetectionProvider>(
      builder: (context, provider, _) {
        final guidance = provider.navigationGuidance;

        if (guidance.pathClear &&
            guidance.highestSeverity == CollisionSeverity.none) {
          return const SizedBox.shrink();
        }

        Color bgColor;
        IconData icon;
        String text;

        if (guidance.highestSeverity == CollisionSeverity.critical) {
          bgColor = Colors.red.withValues(alpha: 0.85);
          icon = Icons.warning;
          text =
              guidance.message.isNotEmpty ? guidance.message : 'Obstacle ahead';
        } else if (guidance.highestSeverity == CollisionSeverity.medium) {
          bgColor = Colors.orange.withValues(alpha: 0.8);
          icon = Icons.warning_amber;
          text =
              guidance.message.isNotEmpty ? guidance.message : 'Object ahead';
        } else if (!guidance.pathClear) {
          bgColor = Colors.blue.withValues(alpha: 0.75);
          icon = Icons.navigation;
          text = guidance.message;
        } else {
          return const SizedBox.shrink();
        }

        return Positioned(
          top: MediaQuery.of(context).padding.top + 60,
          left: 16,
          right: 16,
          child: AnimatedOpacity(
            opacity: 1.0,
            duration: const Duration(milliseconds: 300),
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
              decoration: BoxDecoration(
                color: bgColor,
                borderRadius: BorderRadius.circular(12),
                boxShadow: [
                  BoxShadow(
                    color: bgColor.withValues(alpha: 0.5),
                    blurRadius: 12,
                    spreadRadius: 2,
                  ),
                ],
              ),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  Icon(icon, color: Colors.white, size: 24),
                  const SizedBox(width: 10),
                  Flexible(
                    child: Text(
                      text,
                      style: const TextStyle(
                        color: Colors.white,
                        fontSize: 16,
                        fontWeight: FontWeight.bold,
                      ),
                      textAlign: TextAlign.center,
                    ),
                  ),
                ],
              ),
            ),
          ),
        );
      },
    );
  }

  Widget _buildTopBar() {
    return Positioned(
      top: 0,
      left: 0,
      right: 0,
      child: Container(
        padding: EdgeInsets.only(
          top: MediaQuery.of(context).padding.top + 8,
          left: 16,
          right: 16,
          bottom: 8,
        ),
        decoration: BoxDecoration(
          gradient: LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: [
              Colors.black.withValues(alpha: 0.7),
              Colors.transparent,
            ],
          ),
        ),
        child: Row(
          children: [
            IconButton(
              icon: const Icon(Icons.arrow_back, color: Colors.white),
              onPressed: () => Navigator.of(context).pop(),
            ),
            const Expanded(
              child: Text(
                'Assistive Vision',
                style: TextStyle(
                  color: Colors.white,
                  fontSize: 18,
                  fontWeight: FontWeight.bold,
                ),
                textAlign: TextAlign.center,
              ),
            ),
            if (!_isWeb && _cameras.length > 1)
              IconButton(
                icon: const Icon(Icons.flip_camera_ios, color: Colors.white),
                onPressed: _switchCamera,
              ),
          ],
        ),
      ),
    );
  }

  Widget _buildBottomInfo() {
    return Positioned(
      bottom: 0,
      left: 0,
      right: 0,
      child: Container(
        padding: EdgeInsets.only(
          bottom: MediaQuery.of(context).padding.bottom + 16,
          left: 16,
          right: 16,
          top: 16,
        ),
        decoration: BoxDecoration(
          gradient: LinearGradient(
            begin: Alignment.bottomCenter,
            end: Alignment.topCenter,
            colors: [
              Colors.black.withValues(alpha: 0.8),
              Colors.transparent,
            ],
          ),
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Consumer<DetectionProvider>(
              builder: (context, provider, _) {
                return Row(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 10,
                        vertical: 5,
                      ),
                      decoration: BoxDecoration(
                        color: Colors.black.withValues(alpha: 0.6),
                        borderRadius: BorderRadius.circular(12),
                      ),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Container(
                            width: 8,
                            height: 8,
                            decoration: BoxDecoration(
                              color: _isStreamActive
                                  ? Colors.green
                                  : Colors.grey,
                              shape: BoxShape.circle,
                            ),
                          ),
                          const SizedBox(width: 6),
                          Text(
                            _isStreamActive
                                ? 'Detecting  ${provider.currentFps.round()} FPS  ${provider.inferenceTimeMs.round()}ms'
                                : 'Starting...',
                            style: const TextStyle(
                              color: Colors.white,
                              fontSize: 12,
                            ),
                          ),
                        ],
                      ),
                    ),
                    const SizedBox(width: 8),
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 10,
                        vertical: 5,
                      ),
                      decoration: BoxDecoration(
                        color: Colors.black.withValues(alpha: 0.6),
                        borderRadius: BorderRadius.circular(12),
                      ),
                      child: Text(
                        '${provider.currentDetections.length} objects',
                        style: const TextStyle(
                          color: Colors.white,
                          fontSize: 12,
                        ),
                      ),
                    ),
                  ],
                );
              },
            ),
            const SizedBox(height: 8),
            Consumer<DetectionProvider>(
              builder: (context, provider, _) {
                if (provider.currentDetections.isEmpty) {
                  return const SizedBox.shrink();
                }

                final sorted = List<DetectedObjectState>.from(
                  provider.currentDetections,
                )..sort(
                    (a, b) => a.distanceMeters.compareTo(b.distanceMeters),
                  );

                return Container(
                  constraints: const BoxConstraints(maxHeight: 100),
                  child: ListView.builder(
                    shrinkWrap: true,
                    itemCount: sorted.length.clamp(0, 4),
                    itemBuilder: (context, index) {
                      final detection = sorted[index];
                      final color = _getSeverityColor(detection.severity);
                      return Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 10,
                          vertical: 4,
                        ),
                        margin: const EdgeInsets.only(bottom: 3),
                        decoration: BoxDecoration(
                          color: color.withValues(alpha: 0.3),
                          borderRadius: BorderRadius.circular(6),
                        ),
                        child: Row(
                          children: [
                            Icon(
                              _getZoneIcon(detection.zone),
                              color: color,
                              size: 14,
                            ),
                            const SizedBox(width: 6),
                            Expanded(
                              child: Text(
                                detection.label,
                                style: const TextStyle(
                                  color: Colors.white,
                                  fontSize: 12,
                                  fontWeight: FontWeight.w500,
                                ),
                              ),
                            ),
                            Text(
                              '${detection.distanceMeters.toStringAsFixed(1)}m',
                              style: TextStyle(
                                color: Colors.white.withValues(alpha: 0.8),
                                fontSize: 11,
                              ),
                            ),
                          ],
                        ),
                      );
                    },
                  ),
                );
              },
            ),
          ],
        ),
      ),
    );
  }

  Color _getSeverityColor(CollisionSeverity severity) {
    switch (severity) {
      case CollisionSeverity.critical:
        return Colors.red;
      case CollisionSeverity.medium:
        return Colors.orange;
      case CollisionSeverity.low:
        return Colors.yellow;
      case CollisionSeverity.none:
        return Colors.green;
    }
  }

  IconData _getZoneIcon(NavigationZone zone) {
    switch (zone) {
      case NavigationZone.left:
        return Icons.arrow_left;
      case NavigationZone.slightLeft:
        return Icons.arrow_back;
      case NavigationZone.center:
        return Icons.arrow_upward;
      case NavigationZone.slightRight:
        return Icons.arrow_forward;
      case NavigationZone.right:
        return Icons.arrow_right;
    }
  }
}
