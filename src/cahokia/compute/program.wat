(module
  (func (export "load") (param i64 i64) (result i64) local.get 0)
  (func (export "add") (param i64 i64) (result i64) local.get 0 local.get 1 i64.add)
  (func (export "sub") (param i64 i64) (result i64) local.get 0 local.get 1 i64.sub)
  (func (export "mul") (param i64 i64) (result i64) local.get 0 local.get 1 i64.mul)
  (func (export "cmp") (param i64 i64) (result i64)
    local.get 0 local.get 1 i64.gt_s
    local.get 0 local.get 1 i64.lt_s
    i32.sub i64.extend_i32_s)
  (func (export "min") (param i64 i64) (result i64)
    local.get 0 local.get 1 local.get 0 local.get 1 i64.lt_s select)
  (func (export "max") (param i64 i64) (result i64)
    local.get 0 local.get 1 local.get 0 local.get 1 i64.gt_s select))
