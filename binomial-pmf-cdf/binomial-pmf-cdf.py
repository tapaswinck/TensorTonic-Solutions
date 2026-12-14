import math

def binomial_pmf_cdf(n: int, p: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """

    P_pmf = math.comb(n, k) * (p ** k) * ((1 - p) ** (n - k))

    P_cdf_list = []
    for i in range(k+1):

        p_cdf = math.comb(n, i) * (p **i) * ((1 - p) ** (n - i))
        P_cdf_list.append(p_cdf)

    
    P_cdf = sum(P_cdf_list)

    return {
        "pmf": P_pmf,
        "cdf": P_cdf 
    }