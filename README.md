A Full-Stack Machine Learning application for predicting health risks related to Diabetes, Heart Disease, and Liver Disease.

## Project Description
This system utilizes Machine Learning models (Random Forest) to analyze patient symptoms and medical data.[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHsvIs5sLmXsSx-BNV-CYtHtmFRUy4jfr9XAvdSAKdtBDzdLonQkwsSsr_p-d5FEOaBmmE7LHGalaFM1dQgVp6bzOjIbvcJU9oMXoW90tS1ixOkL5HVUWRLTvY9m4PSI70agP3jU6E%3D)][[6](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQE6xW6v3LE51vZxqgi2bxyMd0lVzdAT5vewZYT9Oww3rJziDTfpfjsAxQf-FN7bokZJrb0WdTkabhdwcsrHsjbV65KxITHdQ7r1zuspliezX85aXx7JDWOqAixsE9S4ZJ3YtFIQw5OmEDem5ILYLZ83i4JHCCQ-FcKZPe3yQfy4R5OIwWYESq6j1-P9lmfeztSqav1JP7DL)] It features a Flask-based Backend API and a modern Streamlit Dashboard for user interaction.[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHsvIs5sLmXsSx-BNV-CYtHtmFRUy4jfr9XAvdSAKdtBDzdLonQkwsSsr_p-d5FEOaBmmE7LHGalaFM1dQgVp6bzOjIbvcJU9oMXoW90tS1ixOkL5HVUWRLTvY9m4PSI70agP3jU6E%3D)]

## Core Features[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHsvIs5sLmXsSx-BNV-CYtHtmFRUy4jfr9XAvdSAKdtBDzdLonQkwsSsr_p-d5FEOaBmmE7LHGalaFM1dQgVp6bzOjIbvcJU9oMXoW90tS1ixOkL5HVUWRLTvY9m4PSI70agP3jU6E%3D)][[7](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHTTrjVu83XWbWlCr6mXXD3qfsNW5BsqlliC8bHfDNzQGwu70-ynS1NIgAa8wfk22zZLaEwiDaHyrqwmbBg0gxlHRneF86KTDLIQ2ksxhoxUp0GQdnHxx0nuxt65BBpWZEqdHMtrcrTKtdqQ7wE-jb3QBBBz6E-rhgONw%3D%3D)]
- Multi-disease support (Heart, Liver, Diabetes)
- Real-time probability visualization
- Specialist doctor recommendations
- Automated medical data preprocessing[[1](https://www.google.com/url?sa=E&q=https%3A%2F%2Fvertexaisearch.cloud.google.com%2Fgrounding-api-redirect%2FAUZIYQHsvIs5sLmXsSx-BNV-CYtHtmFRUy4jfr9XAvdSAKdtBDzdLonQkwsSsr_p-d5FEOaBmmE7LHGalaFM1dQgVp6bzOjIbvcJU9oMXoW90tS1ixOkL5HVUWRLTvY9m4PSI70agP3jU6E%3D)]

## Tech Stack
- **Python 3.10+**
- **Frameworks:** Flask (Backend), Streamlit (Frontend)
- **ML Libraries:** Scikit-learn, Joblib, Pandas, Numpy
- **Visuals:** Matplotlib, Seaborn

## Setup Instructions

1. **Clone & Install:**
   ```bash
   git clone https://github.com/omkarp12-git/health-risk-predictor.git
   cd health-risk-predictor
   pip install -r requirements.txt

**Train Models:**   
python training/train_diabetes.py
python training/train_heart.py
python training/train_liver.py

**Run Application:**
Terminal 1 (Backend): python backend/app.py
Terminal 2 (Frontend): streamlit run frontend/streamlit_app.py
