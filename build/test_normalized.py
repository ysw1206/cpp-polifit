import polyfit_cpp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# CSV 로드
df = pd.read_csv("./000250.csv")

x_data = np.array(df.index, dtype=float)
y_data = np.array(df['low'].values, dtype=float)

# x 정규화 (0~1 범위로)
x_min = x_data.min()
x_max = x_data.max()
x_normalized = (x_data - x_min) / (x_max - x_min)

# 차수 설정
max_degree = 36

print(f"데이터 개수: {len(x_data)}")
print(f"원본 x 범위: {x_data.min()} ~ {x_data.max()}")
print(f"정규화된 x 범위: {x_normalized.min()} ~ {x_normalized.max()}")
print(f"y 범위: {y_data.min():.2f} ~ {y_data.max():.2f}")
print(f"사용된 다항식 차수: {max_degree}")
print()

# NumPy polyfit (정규화된 x)
print("=== NumPy polyfit (정규화된 x) ===")
np_coeffs = np.polyfit(x_normalized, y_data, max_degree)
np_pred = np.polyval(np_coeffs, x_normalized)
np_rmse = np.sqrt(np.mean((y_data - np_pred)**2))
print(f"NumPy 계수 (첫 5개): {np_coeffs[:5]}")
print(f"NumPy 예측값 (첫 5개): {np_pred[:5]}")
print(f"NumPy RMSE: {np_rmse:.2f}")
print()

# C++ polyfit (정규화된 x)
print("=== C++ polyfit (정규화된 x) ===")
cpp_coeffs = polyfit_cpp.polyfit(x_normalized, y_data, max_degree)
cpp_coeffs_reversed = cpp_coeffs[::-1]
cpp_pred = np.polyval(cpp_coeffs_reversed, x_normalized)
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
print(f"상대 오차: {(diff.mean() / y_data.mean() * 100):.4f}%")
print()

# 극값 찾기
l_min_np = (np.diff(np.sign(np.diff(np_pred))) > 0).nonzero()[0] + 1
l_max_np = (np.diff(np.sign(np.diff(np_pred))) < 0).nonzero()[0] + 1
l_min_cpp = (np.diff(np.sign(np.diff(cpp_pred))) > 0).nonzero()[0] + 1
l_max_cpp = (np.diff(np.sign(np.diff(cpp_pred))) < 0).nonzero()[0] + 1

print("=== 극값 비교 ===")
print(f"NumPy - 극소값: {len(l_min_np)}개, 극대값: {len(l_max_np)}개")
print(f"C++ - 극소값: {len(l_min_cpp)}개, 극대값: {len(l_max_cpp)}개")

# 그래프 그리기
fig, axes = plt.subplots(2, 1, figsize=(14, 12))

# 첫 번째 그래프: NumPy
ax1 = axes[0]
ax1.plot(x_data, y_data, 'b-', label='Original low', linewidth=1, alpha=0.7)
ax1.plot(x_data, np_pred, 'r-', label=f'NumPy Polyfit (degree={max_degree})', linewidth=2)
if len(l_min_np) > 0:
    ax1.scatter(x_data[l_min_np], np_pred[l_min_np], color='green', s=100, zorder=5, label='Local min')
if len(l_max_np) > 0:
    ax1.scatter(x_data[l_max_np], np_pred[l_max_np], color='red', s=100, zorder=5, label='Local max')
ax1.set_xlabel('Index')
ax1.set_ylabel('Low Price')
ax1.set_title(f'NumPy Polyfit (RMSE: {np_rmse:.2f}, normalized x)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 두 번째 그래프: C++
ax2 = axes[1]
ax2.plot(x_data, y_data, 'b-', label='Original low', linewidth=1, alpha=0.7)
ax2.plot(x_data, cpp_pred, 'r-', label=f'C++ Polyfit (degree={max_degree})', linewidth=2)
if len(l_min_cpp) > 0:
    ax2.scatter(x_data[l_min_cpp], cpp_pred[l_min_cpp], color='green', s=100, zorder=5, label='Local min')
if len(l_max_cpp) > 0:
    ax2.scatter(x_data[l_max_cpp], cpp_pred[l_max_cpp], color='red', s=100, zorder=5, label='Local max')
ax2.set_xlabel('Index')
ax2.set_ylabel('Low Price')
ax2.set_title(f'C++ Polyfit (RMSE: {cpp_rmse:.2f}, normalized x)')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('comparison_normalized.png', dpi=150, bbox_inches='tight')
print("Graph saved as 'comparison_normalized.png'")
plt.close()

