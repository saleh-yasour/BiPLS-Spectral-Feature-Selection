import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import mean_squared_error

# ۱. بارگذاری داده‌ها
input_path = r"C:\Users\saleh\Desktop\Spectroscopy\mangos.xlsx"
output_path = r"C:\Users\saleh\Desktop\Spectroscopy\BiPLS_Results.xlsx"

df = pd.read_excel(input_path)
sample_names = df.iloc[:, 0]
X_df = df.iloc[:, 1:-1]
y = df.iloc[:, -1].values
wavelengths = X_df.columns.values
X = X_df.values

# ۲. تنظیمات الگوریتم BiPLS
num_intervals = 20
n_components = 5
cv_folds = 5

intervals = np.array_split(np.arange(X.shape[1]), num_intervals)
active = list(range(num_intervals))
history = []  # ذخیره تاریخچه حذف بازه‌ها
best_rmse, best_active = np.inf, active.copy()

# ۳. حلقه پس‌رونده BiPLS
while len(active) > 1:
    rmses = []
    for idx in active:
        cand = [i for i in active if i != idx]
        cols = np.concatenate([intervals[i] for i in cand])
        lv = min(n_components, len(cols))
        y_pred = cross_val_predict(PLSRegression(
            n_components=lv), X[:, cols], y, cv=cv_folds)
        rmses.append(np.sqrt(mean_squared_error(y, y_pred)))
    
    # حذف بازه‌ای که نبودش کمترین خطا را می‌دهد
    best_drop_pos = int(np.argmin(rmses))
    dropped_id = active.pop(best_drop_pos)
    current_rmse = rmses[best_drop_pos]
    history.append((dropped_id, len(active), current_rmse))
    
    if current_rmse < best_rmse:
        best_rmse = current_rmse
        best_active = active.copy()

# ۴. آماده‌سازی خروجی‌ها
sel_cols = np.sort(np.concatenate([intervals[i] for i in best_active]))
sel_waves = wavelengths[sel_cols]

# شیت رتبه‌بندی بازه‌ها (به ترتیب معکوس حذف؛ آخرین بازه مهم‌ترین است)
ranking_order = [h[0] for h in history] + active
ranking_df = pd.DataFrame({
    "Interval_ID": ranking_order,
    "Rank": range(len(ranking_order), 0, -1),
    "Wavelength_Range": [f"{wavelengths[intervals[i][0]]} - {
        wavelengths[intervals[i][-1]]}" for i in ranking_order]
})

selected_features_df = pd.DataFrame({
    "Selected_Wavelength": sel_waves, "Feature_Index": sel_cols})
selected_data_df = pd.concat([
    sample_names, X_df.iloc[:, sel_cols], df.iloc[:, -1]], axis=1)

# ۵. ذخیره در فایل اکسل با سه شیت
with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
    ranking_df.to_excel(writer,
                         sheet_name="Feature_Ranking", index=False)
    selected_features_df.to_excel(
        writer, sheet_name="Selected_Features", index=False)
    selected_data_df.to_excel(
        writer, sheet_name="Selected_Data", index=False)

# ۶. رسم نمودار میانگین طیف و نواحی انتخاب‌شده
x_axis = np.arange(len(wavelengths))
plt.figure(figsize=(10, 5))
plt.plot(x_axis, X.mean(axis=0),
          color="black", lw=1.5, label="Mean Spectrum")
for i in best_active:
    plt.axvspan(intervals[i][0], intervals[i][-1], color="green", alpha=0.3)
plt.axvspan(0, 0, color="green",
             alpha=0.3, label=f"Selected Intervals (RMSECV={best_rmse:.4f})")
plt.xticks(x_axis[::max(1, len(x_axis)//10)],
            wavelengths[::max(1, len(x_axis)//10)], rotation=45)
plt.xlabel("Wavelength / Feature")
plt.ylabel("Mean Absorbance / Intensity")
plt.title("BiPLS Selected Spectral Regions")
plt.legend()
plt.tight_layout()
plt.show()