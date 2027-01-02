## Regression: tensor must compile on its own, without relying on a
## different module to make C library declarations visible.
import ../src/torchnim/tensor

doAssert ravel([1, 2], [3, 4]) == 6
