import 'package:flutter/material.dart';
import 'detection_screen.dart';
import 'navigation_screen.dart';
import 'emergency_screen.dart';
import 'settings_screen.dart';

class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key});

  Widget buildFeatureCard(
    BuildContext context,
    String title,
    IconData icon,
    Widget screen,
  ) {
    return Card(
      elevation: 5,
      margin: const EdgeInsets.symmetric(vertical: 10),
      child: InkWell(
        borderRadius: BorderRadius.circular(12),
        onTap: () {
          Navigator.push(
            context,
            MaterialPageRoute(builder: (_) => screen),
          );
        },
        child: Padding(
          padding: const EdgeInsets.all(20),
          child: Row(
            children: [
              Icon(
                icon,
                size: 40,
                color: Colors.blue,
              ),
              const SizedBox(width: 20),
              Expanded(
                child: Text(
                  title,
                  style: const TextStyle(
                    fontSize: 22,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
              const Icon(Icons.arrow_forward_ios),
            ],
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text("Bits of Sight"),
        centerTitle: true,
      ),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          children: [
            const SizedBox(height: 10),

            const Text(
              "Assistive Vision System",
              style: TextStyle(
                fontSize: 24,
                fontWeight: FontWeight.bold,
              ),
            ),

            const SizedBox(height: 25),

            buildFeatureCard(
              context,
              "Start Detection",
              Icons.camera_alt,
              const DetectionScreen(),
            ),

            buildFeatureCard(
              context,
              "Navigation",
              Icons.navigation,
              const NavigationScreen(),
            ),

            buildFeatureCard(
              context,
              "Emergency SOS",
              Icons.emergency,
              const EmergencyScreen(),
            ),

            buildFeatureCard(
              context,
              "Settings",
              Icons.settings,
              const SettingsScreen(),
            ),
          ],
        ),
      ),
    );
  }
}