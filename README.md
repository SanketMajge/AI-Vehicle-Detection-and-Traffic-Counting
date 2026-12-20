**AI-Based Vehicle Detection, Tracking and Traffic Counting System**

## Project Overview
This project uses Artificial Intelligence and Computer Vision to detect, classify, track and count vehicles from elevated traffic camera footage.

## Key Features
- Road-wide vehicle detection
- Car, Motorcycle, Bus and Truck classification
- Vehicle tracking using ByteTrack
- Traffic counting in both directions
- Vehicle crossing timestamps
- Automatic CSV and Excel report generation

## Technologies Used
- Python
- YOLOv8
- OpenCV
- ByteTrack
- Pandas
- Excel

## Project Files
- `AI Vehicledetction.py` – Main Python application
- `requirements.txt` – Required Python packages
- `traffic.mp4` – Input traffic video
- `road_vehicle_details.csv` – Vehicle-level results
- `road_vehicle_traffic_report.xlsx` – Traffic summary and detailed report

## Installation

```bash
pip install -r requirements.txt
```

## Run the Project

Update the video path in the Python file, then execute:

```bash
python "AI Vehicledetction.py"
```

## Project Demonstration
See the repository's `traffic.mp4` file for the input footage. Add a link to your recorded project demonstration here.

## Developer
**Sanket Majge**

GitHub: https://github.com/SanketMajge

## Disclaimer
Detection and counting accuracy depend on video quality, camera angle, vehicle size, tracking performance and counting-line calibration. Results should be validated against manual counts.
