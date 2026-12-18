# 🌊 FloodSafe – AI-Based Flood Detection & Safe Route Prediction in Cities

**An AI-powered platform for flood risk detection and safer route prediction in Pune City.**

## 📌 Project Overview

FloodSafe is an AI-based Flood Detection and Safe Route Prediction System designed to identify flood-prone areas and help users find safer routes during heavy rainfall.

The system uses Machine Learning to analyze environmental and geographical factors such as rainfall, elevation, drainage capacity, historical flood records, and proximity to rivers to predict flood risk levels.

It classifies geographical areas into three categories:

- 🟢 Low Risk
- 🟡 Medium Risk
- 🔴 High Risk

The platform also integrates route prediction to help users explore safer alternative routes and avoid potentially flooded areas.

## 🎯 Problem Statement

Urban flooding during heavy rainfall creates serious challenges for transportation and public safety.

Existing navigation systems may not adequately account for localized flood risks. People often lack real-time information about flood-prone roads and safer alternative routes.

FloodSafe aims to address these challenges through AI-based flood prediction and safe route planning.

## ✨ Key Features

- **AI-Based Flood Detection:** Predicts flood risk using a Random Forest Machine Learning algorithm.
- **Three-Level Risk Classification:** Categorizes locations into Low, Medium, and High flood risk.
- **Safe Route Prediction:** Uses Dijkstra's shortest path algorithm to identify alternative routes.
- **Geographical Analysis:** Considers rainfall, elevation, drainage capacity, historical flood risk, and proximity to rivers.
- **Interactive Map:** Helps users visualize flood-prone areas and recommended routes.
- **Pune City Focus:** Designed with a focus on urban flood-risk analysis in Pune.

## 🤖 Machine Learning Algorithm

**Random Forest Classifier**

The Random Forest algorithm is used to classify flood risk levels based on multiple environmental and geographical parameters.

**Input Features:**
- Rainfall
- Elevation
- Drainage Capacity
- Historical Flood Risk
- Proximity to Rivers

**Output Classes:**
- Low Flood Risk
- Medium Flood Risk
- High Flood Risk

The project dataset contains approximately 120,975 training examples.

## 🗺️ Route Prediction Algorithm

**Dijkstra's Shortest Path Algorithm**

Dijkstra's algorithm is used to identify suitable alternative routes while considering flood-affected locations.

The project uses:
- OpenStreetMap for geographical map data.
- OSRM for route-related processing.
- Dijkstra's algorithm for shortest-path calculation.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Random Forest, Scikit-learn |
| Data Processing | Pandas, NumPy |
| Frontend | HTML, CSS, JavaScript |
| Backend | Python |
| Mapping | OpenStreetMap |
| Routing | Dijkstra's Algorithm, OSRM |
| Deployment | Vercel |

## ⚙️ Project Workflow

1. Collect rainfall, geographical, and historical flood-related data.
2. Preprocess the dataset and prepare input features.
3. Train the Random Forest classification model.
4. Predict flood risk levels for geographical locations.
5. Identify flood-prone areas.
6. Process geographical routes using mapping and routing data.
7. Apply Dijkstra's algorithm to identify suitable alternative routes.
8. Display flood-risk information and route recommendations through the web interface.

## 📂 Project Structure

```text
FloodSafe-Pune/
│
├── data/
│
├── model/
│
├── templates/
│
├── app.py
├── flood_detection.py
├── route_predictor.py
├── train_model.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/Shivampawar-45/FloodSafe---Pune.git
```

**2. Navigate to the project directory**

```bash
cd FloodSafe---Pune
```

**3. Install the required dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
python app.py
```

Open the local URL displayed in your terminal to access the application.

## 🌐 Live Demo

**Project Website:** https://floodsafe-pune.vercel.app/

**GitHub Repository:** https://github.com/Shivampawar-45/FloodSafe---Pune

## 🔮 Future Enhancements

- Integration with live IMD weather APIs.
- IoT-based water-level monitoring sensors.
- Real-time flood alerts and notifications.
- Improved dynamic route recommendations.
- Mobile-friendly Progressive Web Application (PWA).

## 👨‍💻 Developer Team

This project was collaboratively developed by a team of three members.

### Team Members

1. **Shivam Pawar**
   - B.Tech – Information Technology
   - GitHub: [@Shivampawar-45](https://github.com/Shivampawar-45)

2. **Sahil Deshmukh**
   - B.Tech – Information Technology

3. **Shivam Shelake**
   - B.Tech – Information Technology
   - GitHub: [@shivam-engnr](https://github.com/shivam-engnr)

**Project Domain:** Artificial Intelligence & Machine Learning

**Project Title:** AI-Based Flood Detection & Safe Route Prediction in Cities

---

⭐ If you find this project interesting, consider giving this repository a star!

⭐ If you find this project interesting, consider giving this repository a star!
