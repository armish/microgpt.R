# The most atomic way to train and inference a GPT in pure, dependency-free R.
# This file is the complete algorithm.
# Everything else is just efficiency.
#
# Ported to R from @karpathy's microgpt.py
# Original: https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95

set.seed(42) # Let there be order among chaos

# Let there be an input dataset `docs`: character vector of documents (e.g. a dataset of names)
if (!file.exists("input.txt")) {
  names_url <- "https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt"
  download.file(names_url, "input.txt", quiet = TRUE)
}
docs <- trimws(readLines("input.txt", warn = FALSE))
docs <- docs[nchar(docs) > 0]
docs <- sample(docs) # shuffle
cat(sprintf("num docs: %d\n", length(docs)))

# Let there be a Tokenizer to translate strings to discrete symbols and back
uchars <- sort(unique(strsplit(paste(docs, collapse = ""), "")[[1]])) # unique characters
BOS <- length(uchars) + 1 # token id for BOS (1-indexed)
vocab_size <- length(uchars) + 1
cat(sprintf("vocab size: %d\n", vocab_size))

# Let there be Autograd, to recursively apply the chain rule through a computation graph
# Value objects are R environments with S3 class "Value" for reference semantics + operator overloading
Value <- function(data, children = list(), local_grads = list()) {
  v <- new.env(parent = emptyenv())
  v$data <- data
  v$grad <- 0
  v$children <- children
  v$local_grads <- local_grads
  class(v) <- "Value"
  v
}

`+.Value` <- function(a, b) {
  if (!inherits(a, "Value")) a <- Value(a)
  if (!inherits(b, "Value")) b <- Value(b)
  Value(a$data + b$data, list(a, b), list(1, 1))
}

`*.Value` <- function(a, b) {
  if (!inherits(a, "Value")) a <- Value(a)
  if (!inherits(b, "Value")) b <- Value(b)
  Value(a$data * b$data, list(a, b), list(b$data, a$data))
}

`^.Value` <- function(a, b) {
  # b is always a plain numeric exponent
  Value(a$data^b, list(a), list(b * a$data^(b - 1)))
}

`-.Value` <- function(a, b) {
  if (missing(b)) return(a * -1)
  a + (b * -1)
}

`/.Value` <- function(a, b) {
  if (!inherits(a, "Value")) a <- Value(a)
  if (!inherits(b, "Value")) b <- Value(b)
  a * b^(-1)
}

val_log <- function(v) {
  Value(log(v$data), list(v), list(1 / v$data))
}

val_exp <- function(v) {
  Value(exp(v$data), list(v), list(exp(v$data)))
}

val_relu <- function(v) {
  Value(max(0, v$data), list(v), list(as.numeric(v$data > 0)))
}

val_sum <- function(vals) {
  # Sum a list of Value objects
  result <- vals[[1]]
  if (length(vals) > 1) {
    for (i in 2:length(vals)) {
      result <- result + vals[[i]]
    }
  }
  result
}

backward <- function(loss) {
  # Topological sort
  topo <- list()
  visited <- new.env(parent = emptyenv()) # use env as identity-based set
  build_topo <- function(v) {
    id <- format(v) # unique address string for this environment
    if (!is.null(visited[[id]])) return()
    visited[[id]] <- TRUE
    for (child in v$children) {
      build_topo(child)
    }
    topo[[length(topo) + 1]] <<- v
  }
  build_topo(loss)
  loss$grad <- 1
  for (i in rev(seq_along(topo))) {
    v <- topo[[i]]
    for (j in seq_along(v$children)) {
      child <- v$children[[j]]
      local_grad <- v$local_grads[[j]]
      child$grad <- child$grad + local_grad * v$grad
    }
  }
}

# Initialize the parameters, to store the knowledge of the model.
n_embd <- 16L     # embedding dimension
n_head <- 4L      # number of attention heads
n_layer <- 1L     # number of layers
block_size <- 16L # maximum sequence length
head_dim <- n_embd %/% n_head # dimension of each head

make_matrix <- function(nout, nin, std = 0.08) {
  lapply(1:nout, function(r) lapply(1:nin, function(c) Value(rnorm(1, 0, std))))
}

state_dict <- list()
state_dict[["wte"]] <- make_matrix(vocab_size, n_embd)
state_dict[["wpe"]] <- make_matrix(block_size, n_embd)
state_dict[["lm_head"]] <- make_matrix(vocab_size, n_embd)
for (i in seq_len(n_layer)) {
  li <- i - 1 # 0-indexed layer name to match Python
  state_dict[[sprintf("layer%d.attn_wq", li)]] <- make_matrix(n_embd, n_embd)
  state_dict[[sprintf("layer%d.attn_wk", li)]] <- make_matrix(n_embd, n_embd)
  state_dict[[sprintf("layer%d.attn_wv", li)]] <- make_matrix(n_embd, n_embd)
  state_dict[[sprintf("layer%d.attn_wo", li)]] <- make_matrix(n_embd, n_embd)
  state_dict[[sprintf("layer%d.mlp_fc1", li)]] <- make_matrix(4 * n_embd, n_embd)
  state_dict[[sprintf("layer%d.mlp_fc2", li)]] <- make_matrix(n_embd, 4 * n_embd)
}

# Flatten params into a single list of Value objects
params <- list()
for (mat in state_dict) {
  for (row in mat) {
    for (p in row) {
      params[[length(params) + 1]] <- p
    }
  }
}
cat(sprintf("num params: %d\n", length(params)))

# Define the model architecture: a stateless function mapping token sequence and parameters to logits.
# Follow GPT-2, blessed among the GPTs, with minor differences: layernorm -> rmsnorm, no biases, GeLU -> ReLU
linear <- function(x, w) {
  # x: list of Value, w: list of lists of Value (nout x nin)
  lapply(w, function(wo) {
    val_sum(mapply(function(wi, xi) wi * xi, wo, x, SIMPLIFY = FALSE))
  })
}

softmax <- function(logits) {
  max_val <- max(sapply(logits, function(v) v$data))
  exps <- lapply(logits, function(v) val_exp(v + (-max_val)))
  total <- val_sum(exps)
  lapply(exps, function(e) e / total)
}

rmsnorm <- function(x) {
  n <- length(x)
  squared <- lapply(x, function(xi) xi * xi)
  ms <- val_sum(squared) / n
  scale <- (ms + 1e-5)^(-0.5)
  lapply(x, function(xi) xi * scale)
}

gpt <- function(token_id, pos_id, keys, values) {
  # Note: keys and values are lists-of-lists (KV cache). Since R lists are copy-on-modify,
  # we return the updated keys/values along with logits.
  tok_emb <- state_dict[["wte"]][[token_id]] # list of Value
  pos_emb <- state_dict[["wpe"]][[pos_id]]
  x <- mapply(function(t, p) t + p, tok_emb, pos_emb, SIMPLIFY = FALSE)
  x <- rmsnorm(x)

  for (layer_idx in seq_len(n_layer)) {
    li <- layer_idx - 1 # 0-indexed layer name
    # 1) Multi-head attention block
    x_residual <- x
    x <- rmsnorm(x)
    q <- linear(x, state_dict[[sprintf("layer%d.attn_wq", li)]])
    k <- linear(x, state_dict[[sprintf("layer%d.attn_wk", li)]])
    v_vec <- linear(x, state_dict[[sprintf("layer%d.attn_wv", li)]])
    keys[[layer_idx]][[length(keys[[layer_idx]]) + 1]] <- k
    values[[layer_idx]][[length(values[[layer_idx]]) + 1]] <- v_vec
    x_attn <- list()
    for (h in seq_len(n_head)) {
      hs <- (h - 1) * head_dim # 0-based offset
      q_h <- q[(hs + 1):(hs + head_dim)]
      k_h <- lapply(keys[[layer_idx]], function(ki) ki[(hs + 1):(hs + head_dim)])
      v_h <- lapply(values[[layer_idx]], function(vi) vi[(hs + 1):(hs + head_dim)])
      n_kv <- length(k_h)
      attn_logits <- lapply(1:n_kv, function(t) {
        val_sum(mapply(function(qj, kj) qj * kj, q_h, k_h[[t]], SIMPLIFY = FALSE)) / head_dim^0.5
      })
      attn_weights <- softmax(attn_logits)
      head_out <- lapply(1:head_dim, function(j) {
        val_sum(lapply(1:n_kv, function(t) attn_weights[[t]] * v_h[[t]][[j]]))
      })
      x_attn <- c(x_attn, head_out)
    }
    x <- linear(x_attn, state_dict[[sprintf("layer%d.attn_wo", li)]])
    x <- mapply(function(a, b) a + b, x, x_residual, SIMPLIFY = FALSE)
    # 2) MLP block
    x_residual <- x
    x <- rmsnorm(x)
    x <- linear(x, state_dict[[sprintf("layer%d.mlp_fc1", li)]])
    x <- lapply(x, val_relu)
    x <- linear(x, state_dict[[sprintf("layer%d.mlp_fc2", li)]])
    x <- mapply(function(a, b) a + b, x, x_residual, SIMPLIFY = FALSE)
  }

  logits <- linear(x, state_dict[["lm_head"]])
  list(logits = logits, keys = keys, values = values)
}

# Let there be Adam, the blessed optimizer and its buffers
learning_rate <- 0.01
beta1 <- 0.85
beta2 <- 0.99
eps_adam <- 1e-8
m_buf <- rep(0, length(params)) # first moment buffer
v_buf <- rep(0, length(params)) # second moment buffer

# Repeat in sequence
num_steps <- 1000L
for (step in seq_len(num_steps)) {

  # Take single document, tokenize it, surround it with BOS special token on both sides
  doc <- docs[((step - 1) %% length(docs)) + 1]
  chars <- strsplit(doc, "")[[1]]
  tokens <- c(BOS, match(chars, uchars), BOS) # match gives 1-indexed positions
  n <- min(block_size, length(tokens) - 1)

  # Forward the token sequence through the model, building up the computation graph all the way to the loss.
  keys <- lapply(seq_len(n_layer), function(x) list())
  values <- lapply(seq_len(n_layer), function(x) list())
  losses <- list()
  for (pos_id in seq_len(n)) {
    token_id <- tokens[pos_id]
    target_id <- tokens[pos_id + 1]
    result <- gpt(token_id, pos_id, keys, values)
    logits <- result$logits; keys <- result$keys; values <- result$values
    probs <- softmax(logits)
    loss_t <- val_log(probs[[target_id]]) * (-1)
    losses[[length(losses) + 1]] <- loss_t
  }
  loss <- val_sum(losses) / n # final average loss over the document sequence

  # Backward the loss, calculating the gradients with respect to all model parameters.
  backward(loss)

  # Adam optimizer update
  lr_t <- learning_rate * (1 - (step - 1) / num_steps) # linear learning rate decay
  for (i in seq_along(params)) {
    p <- params[[i]]
    m_buf[i] <- beta1 * m_buf[i] + (1 - beta1) * p$grad
    v_buf[i] <- beta2 * v_buf[i] + (1 - beta2) * p$grad^2
    m_hat <- m_buf[i] / (1 - beta1^step)
    v_hat <- v_buf[i] / (1 - beta2^step)
    p$data <- p$data - lr_t * m_hat / (v_hat^0.5 + eps_adam)
    p$grad <- 0
  }

  cat(sprintf("step %4d / %4d | loss %.4f\n", step, num_steps, loss$data))
}

# Inference: may the model babble back to us
temperature <- 0.5
cat("\n--- inference (new, hallucinated names) ---\n")
for (sample_idx in seq_len(20)) {
  keys <- lapply(seq_len(n_layer), function(x) list())
  values <- lapply(seq_len(n_layer), function(x) list())
  token_id <- BOS
  sample_chars <- character(0)
  for (pos_id in seq_len(block_size)) {
    result <- gpt(token_id, pos_id, keys, values)
    logits <- result$logits; keys <- result$keys; values <- result$values
    scaled_logits <- lapply(logits, function(l) l / temperature)
    probs <- softmax(scaled_logits)
    prob_vals <- sapply(probs, function(p) p$data)
    token_id <- sample(seq_len(vocab_size), 1, prob = prob_vals)
    if (token_id == BOS) break
    sample_chars <- c(sample_chars, uchars[token_id])
  }
  cat(sprintf("sample %2d: %s\n", sample_idx, paste(sample_chars, collapse = "")))
}
