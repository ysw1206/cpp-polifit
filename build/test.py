import polyfit_cpp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# CSV 로드
df = pd.read_csv("./000250.csv")

x_data = np.array(df.index, dtype=float)
y_data = np.array(df['low'].values, dtype=float)

# x 정규화 (0~1 범위로) - 수치적 안정성을 위해 필수!
x_min = x_data.min()
x_max = x_data.max()
x_normalized = (x_data - x_min) / (x_max - x_min)

# 차수 설정 (데이터 크기에 따라 조정)
max_degree = min(50, len(x_data) // 10)            
if max_degree < 3:
    max_degree = 3  # 최소 3차

# C++ polyfit 사용 (정규화된 x로)
pol = polyfit_cpp.polyfit(x_normalized, y_data, max_degree)
# polyfit_cpp returns [a0, a1, a2, ...] but polyval expects [an, ..., a1, a0]
pol_reversed = pol[::-1]
data = np.polyval(pol_reversed, x_normalized)  

l_min = (np.diff(np.sign(np.diff(data))) > 0).nonzero()[0] + 1
l_max = (np.diff(np.sign(np.diff(data))) < 0).nonzero()[0] + 1

print(f"데이터 개수: {len(x_data)}")
print(f"사용된 다항식 차수: {max_degree}")
print(f"극소값 개수: {len(l_min)}, 인덱스: {l_min}")
print(f"극대값 개수: {len(l_max)}, 인덱스: {l_max}")
print(f"핏팅된 곡선 개수: {len(data)}")
print(f"핏팅된 곡선: {data}")

# 그래프 그리기
plt.figure(figsize=(14, 8))

# 원본 데이터
plt.plot(x_data, y_data, 'b-', label='원본 low 값', linewidth=1, alpha=0.7)

# 피팅된 곡선
plt.plot(x_data, data, 'r-', label=f'Polyfit (degree={max_degree})', linewidth=2)

# 극소값 표시
if len(l_min) > 0:
    plt.scatter(x_data[l_min], data[l_min], color='green', s=100, zorder=5, label='극소값')
    for idx in l_min:
        plt.annotate(f'min: {idx}', (x_data[idx], data[idx]), 
                    textcoords="offset points", xytext=(0,10), ha='center')

# 극대값 표시
if len(l_max) > 0:
    plt.scatter(x_data[l_max], data[l_max], color='red', s=100, zorder=5, label='극대값')
    for idx in l_max:
        plt.annotate(f'max: {idx}', (x_data[idx], data[idx]), 
                    textcoords="offset points", xytext=(0,-15), ha='center')

plt.xlabel('Index')
plt.ylabel('Low Price')
plt.title('원본 데이터 vs Polyfit 곡선 (극대/극소값 표시)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('polyfit_result.png', dpi=150, bbox_inches='tight')
print("\n그래프가 'polyfit_result.png'로 저장되었습니다.")
plt.close()
