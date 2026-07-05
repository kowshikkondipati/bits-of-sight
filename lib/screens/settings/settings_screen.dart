import 'package:flutter/material.dart';

class SettingsScreen extends StatelessWidget {
  const SettingsScreen({super.key});

  Widget buildTile({
    required IconData icon,
    required String title,
    required String subtitle,
    required Widget trailing,
  }) {
    return Card(
      elevation: 2,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
      ),
      child: ListTile(
        leading: Icon(icon, color: Colors.blue),
        title: Text(
          title,
          style: const TextStyle(
            fontWeight: FontWeight.w600,
          ),
        ),
        subtitle: Text(subtitle),
        trailing: trailing,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text("Settings"),
      ),
      body: ListView(
        padding: const EdgeInsets.all(20),
        children: [
          const Text(
            "Application Settings",
            style: TextStyle(
              fontSize: 26,
              fontWeight: FontWeight.bold,
            ),
          ),

          const SizedBox(height: 25),

          buildTile(
            icon: Icons.dark_mode,
            title: "Dark Mode",
            subtitle: "Enable dark theme",
            trailing: Switch(
              value: false,
              onChanged: (_) {},
            ),
          ),

          buildTile(
            icon: Icons.record_voice_over,
            title: "Voice Guidance",
            subtitle: "Enable voice announcements",
            trailing: Switch(
              value: true,
              onChanged: (_) {},
            ),
          ),

          buildTile(
            icon: Icons.speed,
            title: "Speech Speed",
            subtitle: "Normal",
            trailing: const Icon(Icons.arrow_forward_ios, size: 18),
          ),

          buildTile(
            icon: Icons.language,
            title: "Language",
            subtitle: "English",
            trailing: const Icon(Icons.arrow_forward_ios, size: 18),
          ),

          buildTile(
            icon: Icons.visibility,
            title: "Detection Confidence",
            subtitle: "80%",
            trailing: const Icon(Icons.arrow_forward_ios, size: 18),
          ),

          buildTile(
            icon: Icons.notifications,
            title: "Notifications",
            subtitle: "Manage alerts",
            trailing: Switch(
              value: true,
              onChanged: (_) {},
            ),
          ),

          buildTile(
            icon: Icons.lock,
            title: "Permissions",
            subtitle: "Camera, Microphone, Location",
            trailing: const Icon(Icons.arrow_forward_ios, size: 18),
          ),

          buildTile(
            icon: Icons.storage,
            title: "Storage",
            subtitle: "Manage application data",
            trailing: const Icon(Icons.arrow_forward_ios, size: 18),
          ),
        ],
      ),
    );
  }
}