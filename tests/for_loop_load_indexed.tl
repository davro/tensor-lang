// ============================================================================
// TensorLang: load() indexed by the loop variable, so each iteration reads its own batch
// ============================================================================
// `{step}` in the path is replaced by the loop variable's current value (0, 1, 2).
// The three files hold [[1,2],[3,4]], [[10,20],[30,40]] and [[100,200],[300,400]]; their sum
// is [[111,222],[333,444]]. Reading one fixed file three times could not give it.
//
// @EXPECTED
// {"result": [[111.0, 222.0], [333.0, 444.0]]}
let acc: Tensor[f32, (2, 2)] = fill(0.0, (2, 2))

for step in range(3) {
    let x: Tensor[f32, (2, 2)] = load("tests/for_loop_load_indexed_{step}.npy")
    let acc_new = add(acc, x)
    acc = acc_new
}

let result = acc
