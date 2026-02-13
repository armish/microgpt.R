# microgpt.R

An R port of [@karpathy's microgpt.py](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) — the most atomic way to train and inference a GPT in pure, dependency-free R.

## Usage

```bash
Rscript microgpt.R
```

This will download the names dataset (if not already present), train a small GPT for 1000 steps, and then generate 20 hallucinated names.

## Speeding Up with Byte Compilation

R's built-in `compiler` package can byte-compile the code for a modest speedup.

### Option 1: JIT compilation

Add this line to the top of `microgpt.R`, before any other code:

```r
compiler::enableJIT(3)
```

This ensures all functions are byte-compiled on first use. You can also selectively compile the hot functions after their definitions:

```r
linear   <- compiler::cmpfun(linear)
softmax  <- compiler::cmpfun(softmax)
rmsnorm  <- compiler::cmpfun(rmsnorm)
gpt      <- compiler::cmpfun(gpt)
backward <- compiler::cmpfun(backward)
```

### Option 2: Ahead-of-time compilation

Pre-compile the entire script to a `.Rc` file and run that instead:

```r
compiler::cmpfile("microgpt.R", "microgpt.Rc")
compiler::loadcmp("microgpt.Rc")
```
