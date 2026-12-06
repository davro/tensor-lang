// ============================================================================
// TensorLang: {rank} and {step} in one path
// ============================================================================
// {rank} is filled in when the program is parsed (0 in an ordinary run), {step} at each iteration:
// the files read are ..._rank0_0.npy and ..._rank0_1.npy, all ones then all twos, so the sum is 3.
//
// @EXPECTED
// {"result": [[3.0, 3.0], [3.0, 3.0]]}
let acc: Tensor[f32, (2, 2)] = fill(0.0, (2, 2))

for step in range(2) {
    let x: Tensor[f32, (2, 2)] = load("tests/for_loop_load_indexed_rank{rank}_{step}.npy")
    let acc_new = add(acc, x)
    acc = acc_new
}

let result = acc
