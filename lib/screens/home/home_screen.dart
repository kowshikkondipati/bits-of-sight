import 'package:flutter/material.dart';

import '../../widgets/feature_card.dart';
import '../../widgets/status_card.dart';

import '../about/about_screen.dart';
import '../detection/detection_screen.dart';
import '../emergency/emergency_screen.dart';
import '../face/face_recognition_screen.dart';
import '../navigation/navigation_screen.dart';
import '../settings/settings_screen.dart';

class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key});

  void _navigate(BuildContext context, Widget page) {
    Navigator.push(
      context,
      MaterialPageRoute(builder: (_) => page),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text("Bits of Sight"),
        centerTitle: true,
      ),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(20),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Text(
                "Welcome 👋",
                style: TextStyle(
                  fontSize: 18,
                  color: Colors.grey,
                ),
              ),

              const SizedBox(height: 5),

              const Text(
                "Bits of Sight",
                style: TextStyle(
                  fontSize: 34,
                  fontWeight: FontWeight.bold,
                ),
              ),

              const SizedBox(height: 8),

              Text(
                "Helping You Navigate the World",
                style: TextStyle(
                  color: Colors.grey.shade700,
                  fontSize: 16,
                ),
              ),

              const SizedBox(height: 30),

              const Text(
                "Quick Actions",
                style: TextStyle(
                  fontSize: 24,
                  fontWeight: FontWeight.bold,
                ),
              ),

              const SizedBox(height: 15),

              FeatureCard(
                icon: Icons.visibility,
                title: "Object Detection",
                subtitle: "Detect nearby objects using AI",
                color: Colors.blue,
                onTap: () {
                  _navigate(
                    context,
                    const DetectionScreen(),
                  );
                },
              ),

              FeatureCard(
                icon: Icons.navigation,
                title: "Navigation",
                subtitle: "Navigate safely with voice guidance",
                color: Colors.green,
                onTap: () {
                  _navigate(
                    context,
                    const NavigationScreen(),
                  );
                },
              ),

              FeatureCard(
                icon: Icons.face,
                title: "Face Recognition",
                subtitle: "Recognize known people",
                color: Colors.orange,
                onTap: () {
                  _navigate(
                    context,
                    const FaceRecognitionScreen(),
                  );
                },
              ),

              FeatureCard(
                icon: Icons.warning_rounded,
                title: "Emergency SOS",
                subtitle: "Quick emergency assistance",
                color: Colors.red,
                onTap: () {
                  _navigate(
                    context,
                    const EmergencyScreen(),
                  );
                },
              ),

              FeatureCard(
                icon: Icons.settings,
                title: "Settings",
                subtitle: "Configure your application",
                color: Colors.purple,
                onTap: () {
                  _navigate(
                    context,
                    const SettingsScreen(),
                  );
                },
              ),

              FeatureCard(
                icon: Icons.info,
                title: "About",
                subtitle: "Application information",
                color: Colors.teal,
                onTap: () {
                  _navigate(
                    context,
                    const AboutScreen(),
                  );
                },
              ),

              const SizedBox(height: 30),

              const Text(
                "System Status",
                style: TextStyle(
                  fontSize: 24,
                  fontWeight: FontWeight.bold,
                ),
              ),

              const SizedBox(height: 15),

              const StatusCard(
                title: "Backend",
                status: "Ready",
                statusColor: Colors.green,
                icon: Icons.cloud_done,
              ),

              const StatusCard(
                title: "Camera",
                status: "Waiting",
                statusColor: Colors.orange,
                icon: Icons.camera_alt,
              ),

              const StatusCard(
                title: "Voice",
                status: "Ready",
                statusColor: Colors.green,
                icon: Icons.record_voice_over,
              ),

              const StatusCard(
                title: "GPS",
                status: "Ready",
                statusColor: Colors.green,
                icon: Icons.location_on,
              ),

              const SizedBox(height: 30),

              Center(
                child: Text(
                  "Version 1.0.0",
                  style: TextStyle(
                    color: Colors.grey.shade600,
                  ),
                ),
              ),

              const SizedBox(height: 20),
            ],
          ),
        ),
      ),
    );
  }
}