import 'package:flutter/material.dart';
import 'screens/home_screen.dart';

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
      home: const HomeScreen(),
    );
  }
}