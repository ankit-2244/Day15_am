# ============================================================
#  DAY 15 · AM SESSION  —  Probability Theory Assignment
#  Parts A & B
# ============================================================

# ── PART A : CONCEPT APPLICATION ──────────────────────────

# ---------- Scenario 1 : Poisson — Website Traffic ----------
# Distribution : Poisson(λ=200)
# Justification:
#   (1) Requests arrive independently — one request doesn't
#       affect the next.
#   (2) On average λ=200 requests/min arrive at a constant
#       rate, satisfying the stationary-rate assumption.
# P(X > 220)

from scipy import stats
import numpy as np
import matplotlib.pyplot as plt

lam_traffic = 200
p_traffic = 1 - stats.poisson.cdf(220, mu=lam_traffic)
print(f"Scenario 1 | P(X > 220 requests/min) = {p_traffic:.6f}")

# ---------- Scenario 2 : Binomial — Defective Bolts ----------
# Distribution : Binomial(n=50, p=0.02)
# Justification:
#   (1) Each bolt is independently either defective or not
#       → binary outcome.
#   (2) Fixed n=50 trials, constant p=0.02 defect probability.
# P(X = 3)

n_bolts, p_defect = 50, 0.02
p_bolts = stats.binom.pmf(3, n=n_bolts, p=p_defect)
print(f"Scenario 2 | P(X = 3 defective) = {p_bolts:.6f}")

# ---------- Scenario 3 : Normal — Delivery Times ----------
# Distribution : N(μ=45, σ=8)
# Justification:
#   (1) Delivery times cluster symmetrically around a mean
#       (road/traffic conditions average out).
#   (2) Sum of many small independent delays → CLT gives Normal.
# P(X > 60) and P(40 < X < 50)

mu_del, sigma_del = 45, 8
p_del_gt60   = 1 - stats.norm.cdf(60, loc=mu_del, scale=sigma_del)
p_del_40_50  = stats.norm.cdf(50, loc=mu_del, scale=sigma_del) \
             - stats.norm.cdf(40, loc=mu_del, scale=sigma_del)
print(f"Scenario 3 | P(delivery > 60 min)        = {p_del_gt60:.6f}")
print(f"Scenario 3 | P(40 < delivery < 50 min)   = {p_del_40_50:.6f}")

# ---------- Scenario 4 : Poisson — Customer Arrivals ----------
# Distribution : Poisson(λ = 10/hr = 1/6 per min)
# 6 minutes → λ_6 = 10 * (6/60) = 1.0
# P(X = 0)

lam_cust_6min = 10 * (6 / 60)
p_no_cust = stats.poisson.pmf(0, mu=lam_cust_6min)
print(f"Scenario 4 | P(0 customers in 6 min)     = {p_no_cust:.6f}")

# ---------- Scenario 5 : CLT — Class Average Score ----------
# Suppose individual scores ~ some distribution with
# mean μ (unknown) and std σ (unknown but finite).
# By CLT, with n=35 students:
#   X̄ ~ N(μ, σ²/35)  (approximately)
# We demonstrate with assumed μ=70, σ=15.

mu_score, sigma_score, n_students = 70, 15, 35
se = sigma_score / np.sqrt(n_students)
print(f"\nScenario 5 | CLT class average:")
print(f"  X̄ ~ N(μ={mu_score}, σ²/n = {sigma_score}²/{n_students})")
print(f"  Standard Error = {se:.4f}")
print(f"  P(X̄ > 75) ≈ {1 - stats.norm.cdf(75, mu_score, se):.6f}")

# ──────────────────────────────────────────────────────────
#  Hand-drawn sketches are in the /sketches folder (JPEGs).
# ──────────────────────────────────────────────────────────


# ── PART B : BETA DISTRIBUTION ────────────────────────────

x = np.linspace(0, 1, 500)

configs = [
    (2, 5,  "Beta(2,5)  — right-skewed, prior: coin likely unfair (biased low)"),
    (5, 5,  "Beta(5,5)  — symmetric bell, prior: coin probably fair (~0.5)"),
    (0.5, 0.5, "Beta(0.5,0.5) — U-shape, prior: coin strongly biased either way"),
]

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("Part B — Beta Distribution PDFs", fontsize=14, fontweight='bold')

for ax, (a, b, label) in zip(axes, configs):
    pdf = stats.beta.pdf(x, a, b)
    ax.plot(x, pdf, linewidth=2.2, color='steelblue')
    ax.fill_between(x, pdf, alpha=0.18, color='steelblue')
    ax.set_title(f"Beta({a}, {b})", fontsize=12)
    ax.set_xlabel("θ (coin bias)")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("part_b_beta_pdfs.png", dpi=120)
plt.show()
print("Figure saved: part_b_beta_pdfs.png")

# --- Shape interpretations as prior beliefs ---
print("""
Beta(2,5)   → Skewed toward 0. We believe the coin is MORE LIKELY biased
              toward tails. E[θ] = 2/7 ≈ 0.286.

Beta(5,5)   → Symmetric, peaked at 0.5. We believe the coin is fair
              but allow moderate uncertainty. E[θ] = 0.5.

Beta(0.5,0.5) → U-shaped: almost certain the coin is either very heads-biased
                or very tails-biased, with near-zero probability of fairness.
""")

# --- Bayesian posterior update: Beta(1,1) prior + 7H/3T ---
# Prior: Beta(α=1, β=1)  →  Uniform (all coin biases equally likely)
# Likelihood: 7 heads, 3 tails in 10 flips
# Posterior: Beta(α + heads, β + tails) = Beta(1+7, 1+3) = Beta(8, 4)

alpha_prior, beta_prior   = 1, 1
heads, tails              = 7, 3
alpha_post = alpha_prior + heads    # 8
beta_post  = beta_prior  + tails    # 4

fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.plot(x, stats.beta.pdf(x, alpha_prior, beta_prior),
         label="Prior Beta(1,1) — Uniform", linestyle='--', color='gray', lw=2)
ax2.plot(x, stats.beta.pdf(x, alpha_post, beta_post),
         label=f"Posterior Beta({alpha_post},{beta_post})", color='darkorange', lw=2.5)
ax2.fill_between(x, stats.beta.pdf(x, alpha_post, beta_post),
                 alpha=0.2, color='darkorange')
ax2.axvline(alpha_post/(alpha_post+beta_post), color='darkorange',
            linestyle=':', label=f"Posterior mean = {alpha_post/(alpha_post+beta_post):.3f}")
ax2.set_title("Bayesian Update: Prior → Posterior (7H in 10 flips)", fontsize=13)
ax2.set_xlabel("θ (P(heads))")
ax2.set_ylabel("Density")
ax2.legend()
ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("part_b_bayes_update.png", dpi=120)
plt.show()
print(f"Posterior mean = {alpha_post/(alpha_post+beta_post):.4f}")
print(f"95% credible interval = {stats.beta.interval(0.95, alpha_post, beta_post)}")
print("Figure saved: part_b_bayes_update.png")
