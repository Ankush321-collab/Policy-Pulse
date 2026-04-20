# PolicyPulse
# PolicyPulse 🎯
 
🎯 **AI-powered synthetic population simulator for stress-testing policies**
![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Build Status](https://img.shields.io/badge/build-passing-brightgreen)
 
## What is PolicyPulse?
**AI-powered synthetic population simulator for stress-testing policies**
 
PolicyPulse is an intelligent simulation platform that helps organizations, governments, and researchers test the impact of policies before implementing them in the real world. By creating synthetic populations of virtual citizens with realistic demographic distributions, PolicyPulse simulates how different groups respond to proposed policies over time.
[Features](#features) • [Installation](#installation) • [Usage](#usage) • [Documentation](#documentation) • [Contributing](#contributing)
 
## What Does It Do?
---
 
PolicyPulse enables you to:
## 📋 Table of Contents
 
- **Simulate Policy Impact**: Test how policies affect different demographic groups (income levels, political views, city zones)
- **Predict Population Response**: Understand how citizens' happiness, income, and behavior change over multiple time steps
- **Compare Scenarios**: Run multiple policy simulations side-by-side to choose the best option
- **Analyze Inequalities**: Track wealth gaps, income distribution, and demographic disparities
- **Get Expert Insights**: Receive AI-generated analysis from economist, activist, and business perspectives
- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Environment Variables](#environment-variables)
- [Simulation Modes](#simulation-modes)
- [Development](#development)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)
 
## How Does It Work?
---
 
PolicyPulse uses a hybrid AI approach that combines:
## 🌟 Overview
 
1. **Synthetic Population Generation**: Creates virtual citizens with diverse attributes (age, income, education, political views, location)
2. **Policy Analysis**: Uses AI (Google Gemini LLM) to understand policy text and predict expected impacts
3. **Simulation Engine**: Three simulation modes:
   - **Precision Mode**: LLM-powered reactions for maximum accuracy (slower)
   - **Balanced Mode**: Hybrid approach - LLM for sampling + neural network for scaling (optimal)
   - **Speed Mode**: Pure neural network predictions (fast, offline-capable)
4. **Analytics Dashboard**: Interactive visualizations showing time-series data, demographic breakdowns, and inequality metrics
PolicyPulse is an intelligent simulation platform that helps organizations, governments, and researchers test the impact of policies before implementing them in the real world. By creating synthetic populations of virtual citizens with realistic demographic distributions, PolicyPulse simulates how different groups respond to proposed policies over time.
 
## Main Use Cases
### What Does It Do?
 
- **Government Policy Testing**: Evaluate tax reforms, welfare programs, housing policies before implementation
- **Corporate Strategy**: Test employee policies, benefit changes, or organizational initiatives
- **Research & Education**: Study policy impacts, demographic responses, and social dynamics
- **Urban Planning**: Simulate zoning changes, transportation policies, or development plans
- **Social Impact Analysis**: Understand how policies affect different communities and reduce inequalities
PolicyPulse enables you to:
 
## Quick Start
- **📊 Simulate Policy Impact**: Test how policies affect different demographic groups (income levels, political views, city zones)
- **🔮 Predict Population Response**: Understand how citizens' happiness, income, and behavior change over multiple time steps
- **⚖️ Compare Scenarios**: Run multiple policy simulations side-by-side to choose the best option
- **📈 Analyze Inequalities**: Track wealth gaps, income distribution, and demographic disparities
- **💡 Get Expert Insights**: Receive AI-generated analysis from economist, activist, and business perspectives
 
### Prerequisites
---
 
- Python 3.10 or higher
- Git
- Google Gemini API key (free tier available - for Precision/Balanced modes)
## 🏗️ Architecture & Tech Stack
 
### Installation
PolicyPulse uses a **hybrid AI approach** that combines multiple inference strategies:
 
**Step 1: Clone the Repository**
| Component | Technology | Purpose |
|-----------|-----------|---------|
| **LLM Provider** | Nebius AI (OpenAI-compatible) | Natural language policy analysis & citizen reactions |
| **ML Engine** | Scikit-learn MLP | Fast neural network predictions for Speed mode |
| **Frontend** | Streamlit | Interactive dashboard & visualizations |
| **Visualization** | Plotly | Time-series charts, demographic breakdowns |
| **Data Processing** | Pandas, NumPy | Population generation & metrics calculation |

### Simulation Architecture

1. **Synthetic Population Generation**: Creates virtual citizens with diverse attributes (age, income, education, political views, location)
2. **Policy Analysis**: Uses AI (Nebius LLM) to understand policy text and predict expected impacts
3. **Simulation Engine**: Three simulation modes (see below)
4. **Analytics Dashboard**: Interactive visualizations showing time-series data, demographic breakdowns, and inequality metrics

---

## ✨ Features

### Three Simulation Modes

| Mode | Speed | Accuracy | API Required | Best For |
|------|-------|----------|--------------|----------|
| **🎯 Precision** | Slow (~1-2s/citizen) | Maximum | Yes (Nebius) | High-stakes policy decisions, detailed analysis |
| **⚖️ Balanced** | Medium (~10-50ms/citizen) | High | Yes (Nebius) | Most use cases, optimal speed/accuracy tradeoff |
| **🚀 Speed** | Fast (~1ms/citizen) | Good | No | Rapid prototyping, offline usage, bulk simulations |

---

## 🚀 Installation

### Prerequisites

- **Python 3.10** or higher
- **Git**
- **Nebius API key** (free tier available - required for Precision/Balanced modes)
- **4GB+ RAM** recommended (8GB+ for large populations)
- **2GB disk space** (for model caching)

### Quick Start

**Step 1: Clone the Repository**
 
 ```bash
git clone https://github.com/yourusername/PolicyPulse.git
git clone https://github.com/Ankush321-collab/Policy-Pulse.git
 cd PolicyPulse
 ```
 
**Step 2: Create Virtual Environment**
**Step 2: Create Virtual Environment**
 
 ```bash
 # Windows
 python -m venv venv
venv\Scripts\activate
venv\Scripts\activate
 
 # Linux/Mac
 python3 -m venv venv
 source venv/bin/activate
 ```
 
**Step 3: Install Requirements**
**Step 3: Install Requirements**
 
 ```bash
 pip install -r requirements.txt
 ```
 
**Step 4: Configure Environment (Optional for Speed Mode)**
**Step 4: Configure Environment**
 
 Create a `.env` file in the project root:
 
 ```bash
# Window
# Windows
copy .env.example .env

# Linux/Mac
cp .env.example .env
```

Edit the `.env` file with your configuration:

```env
# Required for Precision/Balanced modes
NEBIUS_API_KEY=your_nebius_api_key_here

# Optional: Backup API keys for rotation
NEBIUS_API_KEY_2=your_backup_key_1
NEBIUS_API_KEY_3=your_backup_key_2

# Optional: Debug mode
DEBUG=false

# Optional: Simulation defaults
DEFAULT_POPULATION_SIZE=1000
DEFAULT_SIMULATION_STEPS=5
NN_MIN_TRAINING_SAMPLES=500

# Optional: Logging
LOG_FILE=logs/policypulse.log
```

**Step 5: Run the Application**

```bash
streamlit run src/app.py
```

The dashboard will open at `http://localhost:8501`

---

## 🎮 Usage

### Basic Workflow

1. **Configure Population**: Set population size, demographic distribution, and city zones
2. **Define Policy**: Enter policy text or select from templates
3. **Choose Mode**: Select Precision, Balanced, or Speed based on your needs
4. **Run Simulation**: Execute multi-step simulation over time
5. **Analyze Results**: Review time-series charts, demographic breakdowns, and AI insights

### Example Policy JSON Structure

```json
{
  "name": "Green Energy Subsidy",
  "description": "30% tax rebate for solar panel installation in residential areas",
  "domain": "Economy",
  "expected_impact": {
    "income_effect": 0.05,
    "happiness_effect": 0.03,
    "target_demographics": ["Middle", "High"]
  }
}
```

---

## 🔧 Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `NEBIUS_API_KEY` | For Precision/Balanced | - | Primary Nebius API key |
| `NEBIUS_API_KEY_2` | No | - | Backup API key #1 |
| `NEBIUS_API_KEY_3` | No | - | Backup API key #2 |
| `DEBUG` | No | `false` | Enable debug logging |
| `DEFAULT_POPULATION_SIZE` | No | `1000` | Default citizen count |
| `DEFAULT_SIMULATION_STEPS` | No | `5` | Default simulation duration |
| `NN_MIN_TRAINING_SAMPLES` | No | `500` | Min samples for NN training |
| `LOG_FILE` | No | - | Path to log file |

---

## 🧪 Development Setup

For developers contributing to PolicyPulse:

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Run linting
flake8 src/
black src/

# Type checking
mypy src/
```

---

## 🛠️ Troubleshooting

### Common Issues

**Issue**: `LLMNotConfiguredError` when running Precision/Balanced modes
- **Solution**: Ensure `NEBIUS_API_KEY` is set in your `.env` file. Get a free key at [Nebius](https://studio.nebius.ai/)

**Issue**: Slow performance in Precision mode
- **Solution**: Switch to Balanced mode for 10x speedup with minimal accuracy loss, or Speed mode for 100x speedup

**Issue**: `ModuleNotFoundError` for src modules
- **Solution**: Ensure you're running from the project root: `streamlit run src/app.py`

**Issue**: Out of memory errors with large populations
- **Solution**: Reduce `DEFAULT_POPULATION_SIZE` or use Speed mode which has lower memory footprint

---

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Built with [Streamlit](https://streamlit.io/) and [Plotly](https://plotly.com/)
- LLM capabilities powered by [Nebius AI](https://nebius.ai/)
- Neural network models using [Scikit-learn](https://scikit-learn.org/)

---

<div align="center">
  <sub>Built with ❤️ by the PolicyPulse team</sub>
</div>
