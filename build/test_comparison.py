import polyfit_cpp
import numpy as np

# 간단한 테스트 데이터
x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
y = np.array([1.0, 2.5, 5.0, 8.5, 13.0, 18.5])  # roughly y = 0.5x^2 + x + 1

degree = 2

print("=== 간단한 테스트 (degree=2) ===")
print(f"x: {x}")
print(f"y: {y}")
print()

# NumPy polyfit
np_coeffs = np.polyfit(x, y, degree)
print(f"NumPy polyfit 계수 (높은 차수부터): {np_coeffs}")

# C++ polyfit
cpp_coeffs = polyfit_cpp.polyfit(x, y, degree)
print(f"C++ polyfit 계수 (반환값 그대로): {cpp_coeffs}")
print(f"C++ polyfit 계수 (뒤집기): {cpp_coeffs[::-1]}")
print()

# 계수 비교
print("=== 계수 비교 ===")
print(f"NumPy: [a2, a1, a0] = {np_coeffs}")
print(f"C++:   [a0, a1, a2] = {cpp_coeffs}")
print(f"C++ reversed:        = {cpp_coeffs[::-1]}")
print()

# 예측값 비교
np_pred = np.polyval(np_coeffs, x)
cpp_pred_wrong = np.polyval(cpp_coeffs, x)
cpp_pred_correct = np.polyval(cpp_coeffs[::-1], x)

print("=== 예측값 비교 ===")
print(f"원본 y:              {y}")
print(f"NumPy 예측:          {np_pred}")
print(f"C++ (뒤집기 전):     {cpp_pred_wrong}")
print(f"C++ (뒤집기 후):     {cpp_pred_correct}")
print()

# 오차 계산
print("=== 오차 (RMSE) ===")
np_error = np.sqrt(np.mean((y - np_pred)**2))
cpp_error_wrong = np.sqrt(np.mean((y - cpp_pred_wrong)**2))
cpp_error_correct = np.sqrt(np.mean((y - cpp_pred_correct)**2))

print(f"NumPy RMSE:          {np_error:.6f}")
print(f"C++ (뒤집기 전):     {cpp_error_wrong:.6f}")
print(f"C++ (뒤집기 후):     {cpp_error_correct:.6f}")

