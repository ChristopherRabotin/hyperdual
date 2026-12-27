hyperdual ![Build Status](https://gitlab.com/chrisrabotin/hyperdual/badges/master/pipeline.svg)
========

Fully-featured Dual Number implementation with features for automatic differentiation of multivariate vectorial functions into gradients.

## Usage

```rust
extern crate hyperdual;

use hyperdual::{Dual, Hyperdual, Float, differentiate};

fn main() {
    // find partial derivative at x=4.0
    let univariate = differentiate(4.0f64, |x| x.sqrt() + Dual::from_real(1.0));
    assert!((univariate - 0.25).abs() < 1e-16, "wrong derivative");

    // find the partial derivatives of a multivariate function
    let x: Hyperdual<f64, 3> = Hyperdual::from_slice(&[4.0, 1.0, 0.0]);
    let y: Hyperdual<f64, 3> = Hyperdual::from_slice(&[5.0, 0.0, 1.0]);

    let multivariate = x * x + (x * y).sin() + y.powi(3);
    assert!((multivariate[0] - 141.91294525072763).abs() < 1e-13, "f(4, 5) incorrect");
    assert!((multivariate[1] - 10.04041030906696).abs() < 1e-13, "df/dx(4, 5) incorrect");
    assert!((multivariate[2] - 76.63232824725357).abs() < 1e-13, "df/dy(4, 5) incorrect");
}
```

### Using a const generic dimension

In `Hyperdual<T, N>`, the first component holds the value and the remaining
`N - 1` components hold derivatives. The same function can compute one
partial derivative or both at once:

```rust
use hyperdual::{Dual, Hyperdual};

fn squared_norm<const N: usize>(x: Hyperdual<f64, N>, y: Hyperdual<f64, N>) -> Hyperdual<f64, N> {
    x * x + y * y
}

// N = 2: differentiate with respect to x only.
let dx = squared_norm(Dual::new(3.0, 1.0), Dual::new(4.0, 0.0));
assert_eq!((dx.real(), dx.dual()), (25.0, 6.0));

// N = 3: seed independent derivatives for x and y.
let x = Hyperdual::<f64, 3>::from_slice(&[3.0, 1.0, 0.0]);
let y = Hyperdual::<f64, 3>::from_slice(&[4.0, 0.0, 1.0]);
let grad = squared_norm(x, y);
assert_eq!((grad[0], grad[1], grad[2]), (25.0, 6.0, 8.0));
```

## Change log
### Version 0.5.2
+ Re-add support for nalgebra Owned Vectors for structures that do not yet support const generics.

##### Previous Work
* [https://github.com/novacrazy/dual_num](https://github.com/novacrazy/dual_num)
* [https://github.com/FreeFull/dual_numbers](https://github.com/FreeFull/dual_numbers)
* [https://github.com/ibab/rust-ad](https://github.com/ibab/rust-ad)
* [https://github.com/tesch1/cxxduals](https://github.com/tesch1/cxxduals)
