import polyfit_cpp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# CSV 로드
df = pd.read_csv("./000250.csv")

x_data = np.array(df.index, dtype=float)
y_data = np.array(df['low'].values, dtype=float)

# 차수 설정
max_degree = 36

print(f"데이터 개수: {len(x_data)}")
print(f"x 범위: {x_data.min()} ~ {x_data.max()}")
print(f"y 범위: {y_data.min():.2f} ~ {y_data.max():.2f}")
print(f"사용된 다항식 차수: {max_degree}")
print()

# NumPy polyfit
print("=== NumPy polyfit ===")
np_coeffs = np.polyfit(x_data, y_data, max_degree)
np_pred = np.polyval(np_coeffs, x_data)
np_rmse = np.sqrt(np.mean((y_data - np_pred)**2))
print(f"NumPy 계수 (첫 5개): {np_coeffs[:5]}")
print(f"NumPy 예측값 (첫 5개): {np_pred[:5]}")
print(f"NumPy RMSE: {np_rmse:.2f}")
print()

# C++ polyfit
print("=== C++ polyfit ===")
cpp_coeffs = polyfit_cpp.polyfit(x_data, y_data, max_degree)
cpp_coeffs_reversed = cpp_coeffs[::-1]
cpp_pred = np.polyval(cpp_coeffs_reversed, x_data)
cpp_rmse = np.sqrt(np.mean((y_data - cpp_pred)**2))
print(f"C++ 계수 (첫 5개, 뒤집기 후): {cpp_coeffs_reversed[:5]}")
print(f"C++ 예측값 (첫 5개): {cpp_pred[:5]}")
print(f"C++ RMSE: {cpp_rmse:.2f}")
print()

# 계수 비교
print("=== 계수 비교 (첫 10개) ===")
print("NumPy:", np_coeffs[:10])
print("C++:  ", cpp_coeffs_reversed[:10])
print()

# 차이 확인
print("=== 예측값 차이 ===")
diff = np.abs(np_pred - cpp_pred)
print(f"최대 차이: {diff.max():.2f}")
print(f"평균 차이: {diff.mean():.2f}")
print()

# 그래프 그리기
fig, axes = plt.subplots(2, 1, figsize=(14, 12))

# 첫 번째 그래프: NumPy
ax1 = axes[0]
ax1.plot(x_data, y_data, 'b-', label='원본 low 값', linewidth=1, alpha=0.7)
ax1.plot(x_data, np_pred, 'r-', label=f'NumPy Polyfit (degree={max_degree})', linewidth=2)
ax1.set_xlabel('Index')
ax1.set_ylabel('Low Price')
ax1.set_title(f'NumPy Polyfit (RMSE: {np_rmse:.2f})')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 두 번째 그래프: C++
ax2 = axes[1]
ax2.plot(x_data, y_data, 'b-', label='원본 low 값', linewidth=1, alpha=0.7)
ax2.plot(x_data, cpp_pred, 'r-', label=f'C++ Polyfit (degree={max_degree})', linewidth=2)
ax2.set_xlabel('Index')
ax2.set_ylabel('Low Price')
ax2.set_title(f'C++ Polyfit (RMSE: {cpp_rmse:.2f})')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('comparison_numpy_vs_cpp.png', dpi=150, bbox_inches='tight')
print("그래프가 'comparison_numpy_vs_cpp.png'로 저장되었습니다.")
plt.close()

