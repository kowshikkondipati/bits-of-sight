import 'package:flutter/material.dart';

class AboutScreen extends StatelessWidget {
  const AboutScreen({super.key});

  Widget infoTile(
    IconData icon,
    String title,
    String value,
  ) {
    return Card(
      elevation: 2,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
      ),
      child: ListTile(
        leading: Icon(
          icon,
          color: Colors.blue,
        ),
        title: Text(
          title,
          style: const TextStyle(
            fontWeight: FontWeight.w600,
          ),
        ),
        subtitle: Text(value),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text("About"),
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(20),
        child: Column(
          children: [

            const CircleAvatar(
              radius: 55,
              backgroundColor: Color(0xFF1565C0),
              child: Icon(
                Icons.visibility,
                size: 55,
                color: Colors.white,
              ),
            ),

            const SizedBox(height: 20),

            const Text(
              "Bits of Sight",
              style: TextStyle(
                fontSize: 30,
                fontWeight: FontWeight.bold,
              ),
            ),

            const SizedBox(height: 8),

            const Text(
              "Your AI Vision Assistant",
              style: TextStyle(
                fontSize: 17,
                color: Colors.grey,
              ),
            ),

            const SizedBox(height: 35),

            infoTile(
              Icons.info,
              "Version",
              "1.0.0",
            ),

            infoTile(
              Icons.person,
              "Developer",
              "Lokesh",
            ),

            infoTile(
              Icons.school,
              "College",
              "CMR College of Engineering & Technology",
            ),

            infoTile(
              Icons.flutter_dash,
              "Frontend",
              "Flutter",
            ),

            infoTile(
              Icons.api,
              "Backend",
              "FastAPI",
            ),

            infoTile(
              Icons.visibility,
              "AI Model",
              "YOLOv8",
            ),

            infoTile(
              Icons.code,
              "Purpose",
              "Assistive application for visually impaired users.",
            ),

            const SizedBox(height: 30),

            const Divider(),

            const SizedBox(height: 10),

            const Text(
              "© 2026 Bits of Sight\nAll Rights Reserved",
              textAlign: TextAlign.center,
              style: TextStyle(
                color: Colors.grey,
              ),
            ),
          ],
        ),
      ),
    );
  }
}