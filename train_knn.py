import os
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def setup_chinese_font(output_dir: str = "outputs") -> None:
    os.makedirs(output_dir, exist_ok=True)
    font_path = os.path.join(output_dir, "NotoSansCJKtc-Regular.otf")
    if not os.path.exists(font_path):
        font_url = (
            "https://github.com/googlefonts/noto-cjk/raw/main/Sans/OTF/"
            "TraditionalChinese/NotoSansCJKtc-Regular.otf"
        )
        try:
            urllib.request.urlretrieve(font_url, font_path)
        except Exception:
            pass

    if os.path.exists(font_path):
        fm.fontManager.addfont(font_path)
        prop = fm.FontProperties(fname=font_path)
        plt.rcParams["font.family"] = prop.get_name()
    else:
        plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Arial Unicode MS"]

    sns.set_theme(style="whitegrid", font=plt.rcParams.get("font.family", "sans-serif"))
    plt.rcParams["axes.unicode_minus"] = False


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    base_url = (
        "https://raw.githubusercontent.com/udacity/deep-learning/master/"
        "first-neural-network/Bike-Sharing-Dataset"
    )
    day_df = pd.read_csv(f"{base_url}/day.csv")
    hour_df = pd.read_csv(f"{base_url}/hour.csv")
    return day_df, hour_df


def plot_advanced_eda(day_df: pd.DataFrame, hour_df: pd.DataFrame, output_dir: str = "outputs") -> None:
    eda_hour = hour_df.copy()
    eda_hour["真實氣溫"] = eda_hour["temp"] * 41.0

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    monthly_trend = day_df.groupby(["yr", "mnth"])["cnt"].mean().reset_index()
    monthly_trend["年份"] = monthly_trend["yr"].map({0: "2011 年", 1: "2012 年"})
    sns.lineplot(data=monthly_trend, x="mnth", y="cnt", hue="年份", marker="o", ax=axes[0])
    axes[0].set_title("宏觀趨勢 (day.csv)：2011 vs. 2012 月均租借量", fontsize=12)
    axes[0].set_xlabel("月份 (1～12 月)")
    axes[0].set_ylabel("每日平均租借量（輛）")
    axes[0].set_xticks(range(1, 13))

    user_type_hr = eda_hour.groupby(["workingday", "hr"])[["registered", "casual"]].mean().reset_index()
    work_hr = user_type_hr[user_type_hr["workingday"] == 1]
    weekend_hr = user_type_hr[user_type_hr["workingday"] == 0]

    axes[1].plot(work_hr["hr"], work_hr["registered"], label="平日 - 註冊用戶（通勤主力）", marker="o")
    axes[1].plot(work_hr["hr"], work_hr["casual"], label="平日 - 臨時用戶", linestyle="--")
    axes[1].plot(weekend_hr["hr"], weekend_hr["registered"], label="假日 - 註冊用戶", alpha=0.75)
    axes[1].plot(weekend_hr["hr"], weekend_hr["casual"], label="假日 - 臨時用戶（休閒觀光）", marker="s")
    axes[1].set_title("雙族群行為拆解 (hour.csv)：平日通勤 vs. 假日休閒", fontsize=12)
    axes[1].set_xlabel("小時 (0～23 時)")
    axes[1].set_ylabel("每小時平均租借量（輛）")
    axes[1].set_xticks(range(0, 24, 3))
    axes[1].legend(fontsize=8.5)

    sns.regplot(
        data=eda_hour.sample(min(2000, len(eda_hour)), random_state=42),
        x="真實氣溫",
        y="cnt",
        order=2,
        scatter_kws={"alpha": 0.25},
        line_kws={"color": "crimson"},
        ax=axes[2],
    )
    axes[2].set_title("氣象影響分析：真實氣溫 (°C) 與租借量關係", fontsize=12)
    axes[2].set_xlabel("實際氣溫（°C）")
    axes[2].set_ylabel("每小時租借量（輛）")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "進階EDA分析圖表_中文版.png"), dpi=150)
    plt.close(fig)


def build_features(hour_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    model_df = hour_df.drop(columns=["instant", "dteday", "casual", "registered"]).copy()
    model_df["hr_sin"] = np.sin(2 * np.pi * model_df["hr"] / 24.0)
    model_df["hr_cos"] = np.cos(2 * np.pi * model_df["hr"] / 24.0)
    model_df["mnth_sin"] = np.sin(2 * np.pi * model_df["mnth"] / 12.0)
    model_df["mnth_cos"] = np.cos(2 * np.pi * model_df["mnth"] / 12.0)
    model_df = model_df.drop(columns=["hr", "mnth"])

    X = model_df.drop(columns=["cnt"])
    y = model_df["cnt"]
    return X, y


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray, label: str) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.asarray(y_true), 1.0))) * 100.0
    r2 = r2_score(y_true, y_pred)
    return {
        "實驗情境": label,
        "平均絕對誤差 (MAE)": round(float(mae), 2),
        "均方誤差 (MSE)": round(float(mse), 2),
        "均方根誤差 (RMSE)": round(float(rmse), 2),
        "平均絕對百分比誤差 (MAPE %)": round(float(mape), 2),
        "決定係數 (R²)": round(float(r2), 4),
    }


def main() -> None:
    output_dir = "outputs"
    setup_chinese_font(output_dir)
    day_df, hour_df = load_datasets()
    plot_advanced_eda(day_df, hour_df, output_dir)

    X, y = build_features(hour_df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    cat_cols = ["season", "weathersit", "weekday"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    prep_unscaled = ColumnTransformer([
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ])
    prep_scaled = ColumnTransformer([
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])

    records = []

    # 情境 A：標準化前後（K=5）
    for name, prep in [("情境A：未標準化 (K=5)", prep_unscaled), ("情境A：標準化後 (K=5)", prep_scaled)]:
        pipe = Pipeline([
            ("prep", prep),
            ("knn", KNeighborsRegressor(n_neighbors=5, metric="euclidean", weights="uniform")),
        ])
        pipe.fit(X_train, y_train)
        records.append(evaluate_predictions(y_test, pipe.predict(X_test), name))

    # 情境 B：K 值敏感度（K = 1..30）
    k_values = list(range(1, 31))
    train_rmses, test_rmses = [], []
    for k in k_values:
        pipe_k = Pipeline([
            ("prep", prep_scaled),
            ("knn", KNeighborsRegressor(n_neighbors=k, metric="euclidean", weights="uniform")),
        ])
        pipe_k.fit(X_train, y_train)
        train_rmses.append(np.sqrt(mean_squared_error(y_train, pipe_k.predict(X_train))))
        test_rmses.append(np.sqrt(mean_squared_error(y_test, pipe_k.predict(X_test))))

    best_k = k_values[int(np.argmin(test_rmses))]
    fig_k, ax_k = plt.subplots(figsize=(10, 5))
    ax_k.plot(k_values, train_rmses, marker="o", linestyle="--", label="訓練集 RMSE")
    ax_k.plot(k_values, test_rmses, marker="s", linewidth=2, label="測試集 RMSE")
    ax_k.axvline(best_k, color="crimson", linestyle=":", label=f"最佳 K 值 = {best_k}")
    ax_k.set_title("K 值敏感度分析（Overfitting vs. 最佳擬合 vs. Underfitting）")
    ax_k.set_xlabel("K 值（鄰居數 n_neighbors）")
    ax_k.set_ylabel("RMSE（單車數量）")
    ax_k.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "k_sensitivity.png"), dpi=150)
    plt.close(fig_k)

    # 情境 C：距離與權重交叉比較
    combos = [
        ("歐氏距離 + 等權重 (uniform)", "euclidean", "uniform"),
        ("歐氏距離 + 距離加權 (distance)", "euclidean", "distance"),
        ("曼哈頓距離 + 等權重 (uniform)", "manhattan", "uniform"),
        ("曼哈頓距離 + 距離加權 (distance)", "manhattan", "distance"),
    ]
    for label, metric_name, weight_mode in combos:
        pipe_c = Pipeline([
            ("prep", prep_scaled),
            ("knn", KNeighborsRegressor(n_neighbors=best_k, metric=metric_name, weights=weight_mode)),
        ])
        pipe_c.fit(X_train, y_train)
        records.append(evaluate_predictions(y_test, pipe_c.predict(X_test), f"情境C (K={best_k})：{label}"))

    # 時間序列依序切割對照
    split_idx = int(len(X) * 0.8)
    pipe_ts = Pipeline([
        ("prep", prep_scaled),
        ("knn", KNeighborsRegressor(n_neighbors=best_k, metric="manhattan", weights="distance")),
    ])
    pipe_ts.fit(X.iloc[:split_idx], y.iloc[:split_idx])
    records.append(evaluate_predictions(y.iloc[split_idx:], pipe_ts.predict(X.iloc[split_idx:]), f"時間序列切割 (K={best_k}, 曼哈頓+距離加權)"))

    summary_df = pd.DataFrame(records)
    summary_path = os.path.join(output_dir, "進階驗證評估指標表_中文版.csv")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(summary_df.to_string(index=False))
    print(f"已輸出結果至 {output_dir}/")


if __name__ == "__main__":
    main()
