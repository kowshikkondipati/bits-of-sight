import 'package:flutter/material.dart';

void main() {
  runApp(const BitsOfSightApp());
}

class BitsOfSightApp extends StatelessWidget {
  const BitsOfSightApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Bits of Sight',
      home: Scaffold(
        appBar: AppBar(
          title: const Text('Bits of Sight'),
        ),
        body: const Center(
          child: Text(
            'Welcome to Bits of Sight',
            style: TextStyle(fontSize: 24),
          ),
        ),
      ),
    );
  }
}