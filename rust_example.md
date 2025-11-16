# Rust에서 Polyfit 사용하기

## 현재 상황
- `polyfit_cpp.cpython-313-darwin.so`는 **Python 전용** 확장 모듈
- pybind11로 빌드되어 Python C API에 의존
- Rust에서 직접 사용 불가능

## 옵션 1: PyO3로 Python 임베딩

### Cargo.toml
```toml
[dependencies]
pyo3 = { version = "0.20", features = ["auto-initialize"] }
numpy = "0.20"
```

### 사용 예시
```rust
use pyo3::prelude::*;
use pyo3::types::PyModule;

fn main() -> PyResult<()> {
    Python::with_gil(|py| {
        let sys = py.import("sys")?;
        sys.getattr("path")?.call_method1("append", ("/path/to/polyfit_cpp/build",))?;
        
        let polyfit = PyModule::import(py, "polyfit_cpp")?;
        println!("Polyfit module loaded: {:?}", polyfit);
        Ok(())
    })
}
```

**장점**: 기존 C++ 코드 재사용
**단점**: Python 런타임 필요, 성능 오버헤드

---

## 옵션 2: Rust 네이티브 구현 (권장)

Eigen을 사용하는 대신 순수 Rust로 구현하거나 Rust 수치 라이브러리 사용:

### 2-1. nalgebra 사용 (Rust 네이티브)
```rust
use nalgebra::{DMatrix, DVector};

fn polyfit(x: &[f64], y: &[f64], degree: usize) -> Vec<f64> {
    let n = x.len();
    let degree = degree.min(n - 1);
    
    // Vandermonde 행렬 생성
    let mut a = DMatrix::zeros(n, degree + 1);
    for i in 0..n {
        let mut p = 1.0;
        for j in 0..=degree {
            a[(i, j)] = p;
            p *= x[i];
        }
    }
    
    let y_vec = DVector::from_row_slice(y);
    
    // SVD로 해결
    let svd = a.svd(true, true);
    let coeffs = svd.solve(&y_vec, 1e-10).unwrap();
    
    coeffs.as_slice().to_vec()
}
```

**장점**: 
- Python 의존성 없음
- 빠른 성능
- 순수 Rust

**단점**: 
- 새로운 구현 필요
- nalgebra 학습 필요

### 2-2. ndarray + ndarray-linalg 사용
```rust
use ndarray::{Array1, Array2};
use ndarray_linalg::LeastSquaresSvd;

fn polyfit(x: &Array1<f64>, y: &Array1<f64>, degree: usize) -> Array1<f64> {
    let n = x.len();
    let mut a = Array2::zeros((n, degree + 1));
    
    for i in 0..n {
        let mut p = 1.0;
        for j in 0..=degree {
            a[[i, j]] = p;
            p *= x[i];
        }
    }
    
    a.least_squares(y).unwrap().solution
}
```

---

## 옵션 3: C++ 코드를 공유 라이브러리로 재빌드

### 1. C++ extern "C" 래퍼 생성
```cpp
// polyfit_ffi.h
#ifdef __cplusplus
extern "C" {
#endif

void polyfit_c(const double* x, const double* y, int n, int degree, double* out);

#ifdef __cplusplus
}
#endif
```

### 2. Rust에서 FFI로 호출
```rust
#[link(name = "polyfit_ffi")]
extern "C" {
    fn polyfit_c(x: *const f64, y: *const f64, n: i32, degree: i32, out: *mut f64);
}

pub fn polyfit(x: &[f64], y: &[f64], degree: usize) -> Vec<f64> {
    let mut result = vec![0.0; degree + 1];
    unsafe {
        polyfit_c(
            x.as_ptr(),
            y.as_ptr(),
            x.len() as i32,
            degree as i32,
            result.as_mut_ptr(),
        );
    }
    result
}
```

---

## 권장 방법

제 추천:

1. **빠른 프로토타입**: PyO3 사용 (현재 C++ 코드 재사용)
2. **프로덕션**: nalgebra로 Rust 네이티브 구현 (최고 성능)

어떤 방법을 선호하시나요? 선택하시면 해당 방법으로 구현을 도와드리겠습니다!

