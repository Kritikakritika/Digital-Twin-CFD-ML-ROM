# ❄️ Cold Storage Physics-Informed Digital Twin

## 📌 Overview
This project presents a **Physics-Informed Digital Twin** for predicting the cooling behavior of products in a cold storage environment. The framework integrates **Computational Fluid Dynamics (CFD)** simulations with **machine learning** to develop a fast and accurate **Machine Learning Reduced Order Model (ML-ROM)**.

The Digital Twin serves as a computationally efficient surrogate for expensive CFD simulations, enabling **real-time temperature prediction** and **operational decision-making** in cold storage systems.

> **Note:** During the research phase, several modeling strategies were explored. The best-performing configuration, referred to as **Strategy 3** in the notebooks, is presented here as the **Final Physics-Informed Digital Twin Model**.

---

## 🎯 Key Features
- 🔹 **Physics-informed ML-ROM** using **21 engineered features**.
- 🔹 **Real-time temperature prediction** using a trained **MLP neural network**.
- 🔹 **Validated against 297 experimental data points**.
- 🔹 **High predictive accuracy** with **R² ≈ 0.99** and **MAE < 1°C**.
- 🔹 Approximately **1000× faster** than traditional CFD simulations.
- 🔹 Interactive **Streamlit web application** for user-friendly predictions.
- 🔹 **Novel porous medium dataset** generated using **ANSYS Fluent**.
- 🔹 Applicable for inlet air velocities from **0.5 to 2.5 m/s**.

---

## 📊 Model Performance

| Metric | Value |
|-------|------|
| **Overall R²** | 0.9884 |
| **MAE** | 0.6221 °C |
| **RMSE** | 0.7864 °C |
| **Experimental Points** | 297 |
| **Velocity Range** | 0.5 – 2.5 m/s |

All velocities satisfy the **MAE < 1°C benchmark**, confirming the reliability of the proposed Digital Twin framework.

---

## 🌐 Streamlit Application

The project includes an interactive **Streamlit** application that allows users to:

- Select **inlet air velocity**.
- Specify **query time**.
- Obtain **instant temperature predictions**.
- Visualize **cooling curves**.
- Compare **all velocities**.
- Display a **confidence band (±MAE)**.
- Download predicted data as **CSV**.

### ▶️ Installation & Usage

```bash
# 1️⃣ Clone the repository
git clone https://github.com/kritikakritika/Cold_Storage_Digital_Twin.git
cd Cold_Storage_Digital_Twin

# 2️⃣ Install required dependencies
pip install -r requirements.txt

# 3️⃣ Run the Streamlit application
streamlit run models/app.py
After running the above commands, the application will automatically open in your browser.
If it does not open, navigate to: http://localhost:8501

## 📊 Model Validation

### 🔹 CFD vs Experimental Comparisons
These figures demonstrate the agreement between CFD simulations and experimental measurements.

![Porous vs Experimental](images/Fig1_PorousVsExp_AllVelocities.png)
![Micro-cluster vs Experimental](images/Fig2_MicroVsExp_AllVelocities.png)

### 🔹 Additional Validation Figures
These plots provide statistical and physical validation of the proposed Digital Twin framework.

![All Models Comparison](images/Fig3_AllModels_AllVelocities.png)
![Residuals](images/Fig4_Residuals_MicroVsExp.png)
![Metrics Summary](images/Fig5_MetricsSummary.png)
![t7/8 Comparison](images/Fig6_t78_Comparison.png)
![Temperature Histograms](images/Fig7_TempHistograms_AllDatasets.png)
![Temperature Shift Overview](images/Fig8_TempShift_Overview.png)

---

## 🤖 Final Physics-Informed Digital Twin Model

The following figures illustrate the performance of the final machine learning-based Digital Twin (referred to as *Strategy 3* during the research phase).

![Cooling Curves](images/final_model_cooling_curves.png)
![Parity Plot](images/final_model_parity_plot.png)
![Performance Summary](images/final_model_performance_summary.png)
![Absolute Error](images/final_model_absolute_error.png)

---

## 🌐 Streamlit Interface

The Streamlit application enables real-time interaction with the Digital Twin model.

![Main Prediction](images/streamlit_main_prediction.png)
![All Velocities](images/streamlit_all_velocities.png)
![Model Information](images/streamlit_model_information.png)

Cold_Storage_Digital_Twin/
├── data/
│   ├── Experimental_Dataset.csv
│   ├── Micro_cluster Dataset.csv
│   └── Porous_Medium Dataset.csv
├── notebooks/
│   ├── digital_twin_training.ipynb
│   └── data_validation.ipynb
├── models/
│   ├── app.py
│   ├── model.pkl
│   ├── scaler.pkl
│   └── t78_mixed.npy
├── images/
│   ├── all_models_comparison_all_velocities.png
│   ├── ...
├── README.md
├── requirements.txt
├── LICENSE          

## 🛠️ Technologies Used

- **ANSYS Fluent** – Computational Fluid Dynamics (CFD) simulations
- **Python** – Core programming language
- **NumPy & Pandas** – Data processing and manipulation
- **Scikit-learn** – Machine learning model development
- **Matplotlib** – Data visualization
- **Streamlit** – Interactive web application deployment
- **Jupyter Notebook** – Model development and experimentation
## 📜 License
This project is licensed under the MIT License.

## 🔮FUTURE WORK

The proposed Physics-Informed Digital Twin provides a robust and efficient framework for predicting cooling behavior in cold storage systems. Several opportunities exist to further enhance and extend this work:

- **Integration with IoT Sensors**  
  Incorporate real-time temperature, humidity, and airflow data from IoT sensors to enable live monitoring and adaptive predictions.

- **Extension to Multiple Agricultural Products**  
  Adapt the model to different fruits and vegetables with varying thermophysical properties to broaden its applicability across the cold chain.

- **Expansion of Operating Conditions**  
  Extend the dataset to include a wider range of inlet air velocities, humidity levels, and storage temperatures for improved generalization.

- **Cloud Deployment and Edge Computing**  
  Deploy the Digital Twin on cloud platforms (e.g., AWS, Azure) or edge devices to facilitate remote access and real-time decision-making.

- **Uncertainty Quantification**  
  Incorporate probabilistic modeling techniques to quantify prediction uncertainty and improve the reliability of operational decisions.

- **Physics-Informed Neural Networks (PINNs)**  
  Integrate governing heat and mass transfer equations directly into the learning framework to enhance physical consistency and extrapolation capability.

- **Energy Optimization of Cold Storage Systems**  
  Utilize the Digital Twin for optimizing energy consumption, airflow distribution, and refrigeration system performance.

- **Integration with Control Systems**  
  Couple the Digital Twin with advanced control strategies (e.g., Model Predictive Control) for automated and optimized cold storage operations.

- **3D Spatial Temperature Prediction**  
  Extend the model to predict spatial temperature distributions within the storage chamber for improved product quality assessment.

- **Digital Twin for Supply Chain Management**  
  Expand the framework to monitor and optimize temperature conditions throughout the entire cold supply chain, including transportation and distribution.
## 🙏 Acknowledgements

The author gratefully acknowledges the use of **ANSYS Fluent** for generating the CFD simulation data used in this study. 

Special thanks to the experimental data reported in **Wang et al. (2024)**, which served as a benchmark for validating the Digital Twin model.

The development of this project was carried out as part of academic research in **Modeling and Simulation**, contributing to advancements in cold storage thermal management.
## 📚 Citation

If you use this work in your research or projects, please cite it as:

```bibtex
@misc{kritika2026digitaltwin,
  title  = {Cold Storage Physics-Informed Digital Twin},
  author = {Kritika},
  year   = {2026},
  howpublished = {\url{https://github.com/kritikakritika/Cold_Storage_Digital_Twin}}
}
```
## 👩‍💻 Author

**Kritika**  
🎓 M.Tech in Modeling and Simulation  

- 🔗 GitHub: https://github.com/kritikakritika  
  
- 📧 Email:dhillonpriya0206@gmail.com
## ⭐ Support

If you find this project useful, please consider giving it a ⭐ on GitHub.  
Your support helps increase the visibility of the project and encourages further development.
