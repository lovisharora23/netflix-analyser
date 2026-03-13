# 🎬 Netflix Content Analyzer

A professional-grade Netflix content analysis and recommendation system built with **Streamlit**, **Plotly**, and **Gemini 2.0 Flash**.

![Netflix Analyzer](https://img.shields.io/badge/Made%20with-Streamlit-red?style=for-the-badge&logo=streamlit)
![Gemini AI](https://img.shields.io/badge/AI-Gemini%20Flash-blue?style=for-the-badge&logo=google)

## 🚀 Features

- **📊 Interactive Dashboard**: Explore 8,000+ titles with Plotly visualizations including genre distributions, content growth trends, and global heatmaps.
- **🤖 AI Recommender**: Describe your "mood" (e.g., *"dark thriller under 2 hours"*) and let Gemini 1.5/2.0 search the actual dataset to give you personalized picks.
- **🔍 Title Search**: Deep-dive into any Netflix title and discover similar content using a custom TF-IDF/Cosine Similarity engine.
- **🌙 Netflix Theme**: Custom CSS for a premium dark-mode interface.

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Visualization**: Plotly
- **AI/LLM**: Google Gemini (via `google-generativeai`)
- **Data Engine**: Pandas + Scikit-Learn (TF-IDF)

## 📦 Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd netflix-analyzer
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API Key**:
   - Create a `.env` file in the root directory.
   - Add your Gemini API key (Get one [here](https://aistudio.google.com/app/apikey)):
     ```env
     GEMINI_API_KEY=your_actual_key_here
     ```

4. **Add Data**:
   - Ensure `data/netflix_titles.csv` is present in the project.

5. **Run the App**:
   ```bash
   streamlit run app.py
   ```

## 📁 Project Structure

```text
netflix-analyzer/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── .env                    # Environment variables (Ignored by Git)
├── modules/
│   ├── data_loader.py      # Data cleaning & caching
│   ├── visualizations.py   # Plotly chart definitions
│   ├── recommender.py      # TF-IDF recommendation logic
│   └── gemini_handler.py   # Gemini API integration
└── data/
    └── netflix_titles.csv  # Netflix dataset
```

---
*Note: This project is for educational purposes. Netflix is a registered trademark of Netflix, Inc.*
