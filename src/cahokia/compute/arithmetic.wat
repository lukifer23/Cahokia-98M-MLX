(module
  (func (export "add") (param i64 i64) (result i64)
    local.get 0
    local.get 1
    i64.add)
  (func (export "sub") (param i64 i64) (result i64)
    local.get 0
    local.get 1
    i64.sub)
  (func (export "cmp") (param i64 i64) (result i64)
    local.get 0
    local.get 1
    i64.gt_s
    local.get 0
    local.get 1
    i64.lt_s
    i32.sub
    i64.extend_i32_s)
  (func (export "sum") (param i64 i64 i64 i64 i64 i64 i64 i64) (result i64)
    local.get 0
    local.get 1
    i64.add
    local.get 2
    i64.add
    local.get 3
    i64.add
    local.get 4
    i64.add
    local.get 5
    i64.add
    local.get 6
    i64.add
    local.get 7
    i64.add))
