import jax
import jax.numpy as jnp

def hessian_vector_product(w: jax.Array, v: jax.Array, x: jax.Array, y: jax.Array, alpha: float) -> jax.Array:
    """
    Returns the float32 Hessian-vector product of shape (D,).
    """

    def function(w):
        
        N = x.shape[0]

        z = x @ w
        sum_weights = (alpha / 4 ) * jnp.sum(w ** 4)

        intermediate_f = (1 / N) * jnp.sum(jax.nn.softplus(z) - y*z)

        return intermediate_f + sum_weights

    grad_f = jax.grad(function)
    _, hv = jax.jvp(grad_f, (w,), (v,))
    return hv