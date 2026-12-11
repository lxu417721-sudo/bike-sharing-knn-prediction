# 基於 KNN 回歸模型之共享單車需求量預測

本專案整合 **UCI Bike Sharing Dataset**（`hour.csv` 與 `day.csv`）及 `Readme.txt` 物理單位還原規範，建構 K 近鄰回歸（`KNeighborsRegressor`）模型，預測每小時共享單車總租借量（`cnt`）。

## 專案結構

```text
bike-sharing-knn-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── notebooks/
│   └── bike_sharing_knn_model.ipynb
├── src/
│   └── train_knn.py
└── outputs/
```

## 快速開始

### 方式一：在本機或終端機執行腳本
```bash
pip install -r requirements.txt
python src/train_knn.py
```

### 方式二：在 Google Colab 開啟
前往 [Google Colab](https://colab.research.google.com/) 上傳 `notebooks/bike_sharing_knn_model.ipynb`，或直接開啟該檔案執行全部儲存格與即時預測模擬器。

## 實驗設計與重點
1. **前處理管線**：移除資料洩漏欄位（`casual`、`registered`）與流水號/日期（`instant`、`dteday`），針對 `hr` 與 `mnth` 進行 $\sin/\cos$ 週期轉換，類別欄位使用 `OneHotEncoder`，數值欄位使用 `StandardScaler`。
2. **三組情境對照**：
   - 情境 A：未標準化 vs. 標準化後效能比較（MAE、MSE、RMSE、MAPE、$R^2$）
   - 情境 B：$K = 1 \sim 30$ 敏感度分析與 Overfitting / Underfitting 觀察
   - 情境 C：歐氏距離 vs. 曼哈頓距離、等權重（`uniform`） vs. 距離加權（`distance`）交叉比較
3. **進階驗證與 EDA**：結合 `day.csv` 跨年度趨勢、`casual` vs. `registered` 雙族群行為拆解，以及隨機切割與時間序列依序切割對照。
