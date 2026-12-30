# Probability & Statistical Modelling

**Meghana Gandhi | AI Architecture · AI Engineering**

Probability distributions, Bayesian inference and uncertainty-aware AI engineering.

How can probability quantify uncertainty and improve engineering decisions across the AI system lifecycle? Four independent computational investigations connect mathematical foundations with model reliability, infrastructure capacity, anomaly detection and probabilistic fault diagnosis.

## Selected Independent Research Findings

| Research investigation | Recorded outcome |
| --- | --- |
| [Binomial — Model Reliability](#milestone-01--binomial-distribution) | False acceptance risk falls from **41.48% to 0.0109%** as evaluation size increases from 20 to 1,000 (true accuracy 75%; acceptance threshold 80%) |
| [Poisson — Infrastructure Capacity](#milestone-02--poisson-distribution) | **132 → 320 requests/second** required for 99.9% arrival-count coverage under bursty traffic at the same mean rate |
| [Gaussian — Anomaly Detection](#milestone-03--gaussian-distribution) | **19.58% fewer missed anomalies** at the selected 2.7σ threshold; false alarms increase from 14 to 38 |
| [Bayesian — Fault Diagnosis](#milestone-04--bayesian-probability--inference) | **70.01% → 91.22% diagnostic accuracy** with all evidence versus prior-only diagnosis under matched assumptions |

All results are from controlled notebook experiments with synthetic data, not production benchmarks.

```mermaid
flowchart LR
    A["Evaluate<br/>Model reliability"] --> B["Provision<br/>Capacity planning"]
    B --> C["Detect<br/>Anomalous latency"]
    C --> D["Diagnose<br/>Fault probabilities"]
    classDef stage fill:#ffffff,stroke:#085c49,stroke-width:3px,color:#143d34
    class A,B,C,D stage
    linkStyle default stroke:#085c49,stroke-width:2.5px
```

## Milestone 01 — Binomial Distribution

**Independent investigation:** Statistical Reliability of AI Model Predictions

**Objective:** Quantify how evaluation sample size affects measured accuracy, acceptance risk and statistical confidence.

**Inputs & assumptions**

| Parameter | Experimental setting |
| --- | --- |
| Evaluation sizes | 20, 50, 100, 500, 1,000 predictions |
| Simulation | 10,000 evaluations per sample size |
| True accuracy | 85% for distribution validation; 75%, 80%, 85% for acceptance scenarios |
| Model acceptance rule | Measured accuracy ≥ 80% |
| Confidence interval | 95% Wilson score interval |
| Planning margin | ±3 percentage points at assumed accuracy 85% |

**Design rationale:** Under independent Bernoulli predictions with a constant success probability, the binomial distribution provides exact probabilities for acceptance and theoretical references for sampling uncertainty.

| Mathematical concept | Formula |
| --- | --- |
| Binomial theorem | $(a+b)^n=\sum_{k=0}^{n}\binom{n}{k}a^{n-k}b^k$ |
| Probability mass function (PMF) | $P(X=k)=\binom{n}{k}p^k(1-p)^{n-k}$ |
| Expected value | $E[X]=np$ |
| Variance | $\mathrm{Var}(X)=np(1-p)$ |
| Measured accuracy | $\hat p=X/n$ |
| Standard deviation of measured accuracy | $\mathrm{SD}(\hat p)=\sqrt{p(1-p)/n}$ |
| Minimum successful predictions | $k_{\min}=\lceil0.8n\rceil$ |
| Acceptance probability | $P(X\ge k_{\min})=\sum_{k=k_{\min}}^n\binom{n}{k}p^k(1-p)^{n-k}$ |
| Wilson confidence interval | $\frac{\hat p+z^2/(2n)\pm z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n}$ |
| Approximate planning sample size | $n\approx z^2p(1-p)/e^2$ |

Here n is the number of trials, p is the true success probability, X is the count of successes, k is a possible count, z ≈ 1.96 for 95% confidence and e is the desired margin. The planning formula uses a normal approximation, not Wilson interval inversion.

**Expected outcome:** Sampling variation and confidence interval widths decrease as sample size increases. False acceptance below the threshold and false rejection above it should diminish.

**Recorded output — distribution validation & sampling variability**

- Maximum absolute difference between theoretical and simulated PMF: 0.003302.
- Empirical accuracy SD decreases from 8.002% to 1.130% (theoretical: 7.984% to 1.129%).

| Exact versus simulated distribution | Sampling variability |
| --- | --- |
| [![Binomial validation](docs/images/p11-bin-match.png)](docs/images/p11-bin-match.png) | [![Accuracy variability](docs/images/p11-bin-sd.png)](docs/images/p11-bin-sd.png) |

**Recorded output — model acceptance & rejection**

Exact risks under true accuracy 75% (false acceptance) and 85% (false rejection):

| Evaluation size | False acceptance | False rejection |
| ---: | ---: | ---: |
| 20 | 41.4842% | 17.0153% |
| 50 | 26.2202% | 11.9917% |
| 100 | 14.8831% | 6.6320% |
| 500 | 0.4904% | 0.1044% |
| 1,000 | **0.0109%** | **0.000847%** |

| Acceptance scenarios | False acceptance and rejection risks |
| --- | --- |
| [![Acceptance scenarios](docs/images/p11-bin-accept.png)](docs/images/p11-bin-accept.png) | [![Decision risks](docs/images/p11-bin-risk.png)](docs/images/p11-bin-risk.png) |

**Recorded output — confidence intervals**

Mean 95% Wilson interval width falls from 29.757 to 4.420 percentage points. The approximate planning calculation yields 545 samples for the stated margin and assumed accuracy.

[![Wilson interval width](docs/images/p11-bin-ci.png)](docs/images/p11-bin-ci.png)

**Theory versus experiment:** Empirical sampling variability agrees closely with theory; finite Monte Carlo sampling explains minor differences. Exact acceptance risk declines for below-threshold models, while acceptance at the true 80% boundary tends toward 50% rather than certainty.

**Engineering implications:** Model acceptance should consider evaluation size and uncertainty, not measured accuracy alone. The planning size is approximate; the threshold comparison is not a formal hypothesis test.

<details>
<summary><strong>View Python implementation — Binomial acceptance probabilities</strong></summary>

Selected excerpt from the executed notebook:

```python
scenario_rng = np.random.default_rng(42)
scenario_rows = []
for true_accuracy in [0.75, 0.80, 0.85]:
    for n in sizes:
        cutoff = (4*n + 4)//5
        # Reuse the original 85% simulation; generate the other scenarios.
        outcomes = counts[n] if true_accuracy == 0.85 else scenario_rng.binomial(n, true_accuracy, size=repeats)
        exact_accept = binom.sf(cutoff-1, n, true_accuracy)
        exact_reject = binom.cdf(cutoff-1, n, true_accuracy)
        simulated_accept = np.mean(outcomes >= cutoff)
        scenario_rows.append({'True accuracy (%)':100*true_accuracy, 'n':n,
                              'Exact acceptance (%)':100*exact_accept,
                              'Simulated acceptance (%)':100*simulated_accept,
                              'Exact rejection (%)':100*exact_reject,
                              'Simulated rejection (%)':100*(1-simulated_accept)})
scenarios = pd.DataFrame(scenario_rows)
display(scenarios.round(4))
```

</details>

## Milestone 02 — Poisson Distribution

**Independent investigation:** Probabilistic Modelling of API Request Arrivals & Infrastructure Capacity Planning

**Objective:** Estimate request-count variability and capacity exceedance under homogeneous and bursty traffic.

**Inputs & assumptions**

| Parameter | Experimental setting |
| --- | --- |
| Simulation | 100,000 one-second intervals |
| Homogeneous rates | 20, 50, 100 requests/second |
| Burst scenario | 90% of intervals at rate 80; 10% at rate 280 |
| Mean burst arrival rate | 100 requests/second |
| Target arrival-count coverage | 95%, 99%, 99.9% |
| Model | Conditionally Poisson arrival counts; fixed capacity per interval |

**Design rationale:** Holding expected traffic constant isolates the impact of changing arrival rates on capacity requirements.

| Mathematical concept | Formula |
| --- | --- |
| Probability mass function (PMF) | $P(X=k)=e^{-\lambda}\lambda^k/k!$ |
| Cumulative distribution function (CDF) | $F(c)=\sum_{k=0}^{c}e^{-\lambda}\lambda^k/k!$ |
| Expected value and variance | $E[X]=\lambda,\quad\mathrm{Var}(X)=\lambda$ |
| Coefficient of variation | $\mathrm{CV}=1/\sqrt{\lambda}$ |
| Capacity exceedance | $P(X>c)=1-F(c)$ |
| Minimum capacity for coverage | $c_\alpha=\min\{c:F(c)\ge\alpha\}$ |
| Mixture CDF | $F_{\mathrm{mix}}(c)=0.9F_{80}(c)+0.1F_{280}(c)$ |
| Total variance | $\mathrm{Var}(X)=E[\Lambda]+\mathrm{Var}(\Lambda)$ |

Here X counts arrivals, λ is the expected number per interval, c is integer capacity, α is target coverage and Λ is the random Poisson rate.

**Expected outcome:** Relative variability decreases with arrival rate. A mixture with the same expected traffic adds between-regime variance and increases upper-tail capacity requirements.

**Recorded output — distribution validation**

| Arrival rate | Empirical mean | Empirical variance | Theoretical CV | Empirical CV |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 19.99368 | 20.00852 | 22.36% | 22.37% |
| 50 | 49.96230 | 49.93910 | 14.14% | 14.14% |
| 100 | 100.01930 | 99.40077 | 10.00% | 9.97% |

[![Poisson theory versus simulation](docs/images/p11-poi-match.png)](docs/images/p11-poi-match.png)

**Recorded output — capacity planning & burst sensitivity**

At rate 100, increasing capacity from 100 to 130 reduces exact exceedance risk from 47.34% to 0.17%. Under the burst mixture, theoretical variance rises from 100 to 3,700 despite the unchanged mean; the simulated variance is 3,691.78.

| Arrival-count coverage | Homogeneous capacity | Bursty capacity |
| --- | ---: | ---: |
| 95% | 117 | 280 |
| 99% | 124 | 302 |
| 99.9% | **132** | **320** |

| Capacity exceedance risk | Sensitivity to burst traffic |
| --- | --- |
| [![Capacity risk](docs/images/p11-poi-risk.png)](docs/images/p11-poi-risk.png) | [![Burst sensitivity](docs/images/p11-poi-burst.png)](docs/images/p11-poi-burst.png) |

**Theory versus experiment:** Empirical means and variances closely match Poisson theory. The increase in high-coverage capacity follows the heavier upper tail, rather than a change in mean traffic.

**Engineering implications:** At 99.9% arrival-count coverage, the burst scenario requires 2.42 times the homogeneous capacity. Average traffic is insufficient for infrastructure planning. This count-based model does not represent queueing, batching, concurrency, actual inference latency or service-level guarantees.

<details>
<summary><strong>View Python implementation — Poisson capacity planning</strong></summary>

Selected excerpt from the executed notebook:

```python
targets=[.95,.99,.999]
rows=[]
for r in rates:
    for q in targets:
        cap=int(poisson.ppf(q,r)); rows.append([r,q,cap,100*(cap/r-1),100*poisson.sf(cap,r),100*np.mean(samples[r]>cap)])
capacity=pd.DataFrame(rows,columns=['Rate','Target','Capacity','Headroom (%)','Exact exceedance (%)','Simulated exceedance (%)']); display(capacity)
burst_rates=np.where(rng.random(N)<.1,280,80)
burst=rng.poisson(burst_rates)
def mix_sf(k): return .9*poisson.sf(k,80)+.1*poisson.sf(k,280)
rows=[]
for q in targets:
    cap=int(poisson.ppf(q,100)); mix_cap=next(k for k in range(600) if mix_sf(k)<=1-q)
    rows.append([q,cap,100*mix_sf(cap),100*np.mean(burst>cap),mix_cap])
display(pd.DataFrame(rows,columns=['Target','Poisson capacity','Mixture exact exceedance (%)','Mixture simulated exceedance (%)','Mixture required capacity']))
```

</details>

## Milestone 03 — Gaussian Distribution

**Independent investigation:** Statistical Anomaly Detection & Threshold Optimisation in AI Systems

**Objective:** Evaluate one-sided latency anomaly detection, optimise a threshold using validation F1 and assess sensitivity to distribution shift.

**Inputs & assumptions**

| Parameter | Experimental setting |
| --- | --- |
| Normal latency | Gaussian mean 200 ms; SD 30 ms |
| Anomalous latency | Gaussian mean 320 ms; SD 50 ms |
| Data | 10,000 baseline, 10,000 validation, 10,000 independent test observations |
| Anomaly prevalence | 5% in validation and test |
| Threshold candidates | 41 Z-score cutoffs between 1 and 5 |
| Robustness | Lognormal behaviour and +30 ms baseline mean shift |

**Design rationale:** Known synthetic distributions supply theoretical references; independent test data assess the threshold selected on validation without further tuning.

| Mathematical concept | Formula |
| --- | --- |
| Gaussian density (PDF) | $f(x)=\frac{1}{\sigma\sqrt{2\pi}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$ |
| Cumulative probability | $F(x)=\Phi((x-\mu)/\sigma)$ |
| Standardisation (Z-score) | $Z=(x-\mu)/\sigma$ |
| Estimated Z-score | $\hat Z=(x-\hat\mu)/\hat\sigma$ |
| Anomaly decision rule | $\hat Z>t$ |
| Ideal one-sided false-alarm probability | $P(Z>t)=1-\Phi(t)$ |
| F1 score | $F_1=\frac{2TP}{2TP+FP+FN}$ |
| Validation threshold selection | $t^*=\arg\max_t F_{1,\mathrm{val}}(t)$ |

Here μ and σ are population mean and standard deviation; their hatted counterparts are estimated from baseline data. Φ is the standard normal CDF; t is the cutoff. TP, FP and FN count true positives, false positives and false negatives.

**Expected outcome:** Lower thresholds may increase recall at the cost of more false alarms. A fixed detector can lose its calibration when the baseline distribution changes.

**Recorded output — Gaussian validation**

Estimated normal latency mean and SD: 199.693 ms and 30.190 ms. Under exact standard-normal assumptions, a one-sided 3σ cutoff has a 0.135% false-alarm probability.

| Empirical versus theoretical baseline | One-sided threshold |
| --- | --- |
| [![Gaussian validation](docs/images/p11-gau-match.png)](docs/images/p11-gau-match.png) | [![Z-score threshold](docs/images/p11-gau-z.png)](docs/images/p11-gau-z.png) |

**Recorded output — threshold optimisation**

The selected cutoff is 2.7σ. Performance on independent test data:

| Metric | 3σ | 2.7σ |
| --- | ---: | ---: |
| Threshold (ms) | 290.26 | 281.21 |
| Precision | 96.23% | 91.02% |
| Recall | 71.40% | **77.00%** |
| F1 | 81.97% | **83.42%** |
| Missed anomalies | 143 | 115 |
| False alarms | 14 | 38 |

**Recorded output — robustness at fixed 2.7σ**

| Distribution | F1 | False alarms |
| --- | ---: | ---: |
| Gaussian | 83.42% | 38 |
| Lognormal | 79.29% | 77 |
| Mean shift | 60.29% | 406 |

| Validation threshold selection | Distribution shift |
| --- | --- |
| [![Threshold optimisation](docs/images/p11-gau-opt.png)](docs/images/p11-gau-opt.png) | [![Distribution robustness](docs/images/p11-gau-shift.png)](docs/images/p11-gau-shift.png) |

**Theory versus experiment:** Estimated baseline moments are close to theory. The lower cutoff reduces missed anomalies by 19.58% while increasing false alarms. A mean shift raises false alarms 10.68-fold compared with the matched Gaussian scenario.

**Engineering implications:** Thresholds require monitoring and recalibration as distributions change. The selected F1 optimum depends on synthetic distributions and anomaly prevalence; operational costs may favour a different threshold.

<details>
<summary><strong>View Python implementation — Gaussian threshold selection</strong></summary>

Selected excerpt from the executed notebook:

```python
def metrics(values, labels, k):
    pred = values > mu+k*sigma
    tn,fp,fn,tp = confusion_matrix(labels,pred,labels=[0,1]).ravel()
    return dict(k=k,threshold_ms=mu+k*sigma,precision=precision_score(labels,pred,zero_division=0),recall=recall_score(labels,pred,zero_division=0),f1=f1_score(labels,pred,zero_division=0),false_alarm=fp/(fp+tn),tn=tn,fp=fp,fn=fn,tp=tp)
results = pd.DataFrame([metrics(val,yval,k) for k in np.linspace(1,5,41)])
best = float(results.loc[results.f1.idxmax(),"k"])
print("Selected k:",best)
print(pd.DataFrame([metrics(test,ytest,k) for k in [3,best]]).to_string(index=False))
```

</details>

## Milestone 04 — Bayesian Probability & Inference

**Independent investigation:** Bayesian Reasoning for Intelligent Root Cause Diagnosis in AI Systems

**Objective:** Compare prior-only, single-signal and multi-evidence probabilistic fault diagnosis, including robustness when model assumptions change.

**Inputs & assumptions**

| Parameter | Experimental setting |
| --- | --- |
| Candidate states | Normal; GPU saturation; vector database bottleneck; network degradation; LLM degradation |
| Monitoring signals | High latency; high GPU utilisation; slow retrieval; high network latency; LLM errors |
| Data | 20,000 synthetic labelled observations per scenario |
| Evidence | Positive or negative binary observations; unknowns omitted |
| Model | Mutually exclusive, exhaustive states; conditionally independent signals given each state |
| Robustness | Prior shift and evidence mismatch |

**Design rationale:** Declared priors and likelihoods provide an interpretable reference for probabilistic diagnosis; controlled mismatch scenarios test the limits of those assumptions.

| Mathematical concept | Formula |
| --- | --- |
| Joint probability | $P(H,E)=P(H)P(E\mid H)$ |
| Marginal probability | $P(E)=\sum_i P(H_i)P(E\mid H_i)$ |
| Bayes' theorem | $P(H_i\mid E)=\frac{P(E\mid H_i)P(H_i)}{\sum_j P(E\mid H_j)P(H_j)}$ |
| Multi-evidence posterior | $P(H_i\mid E_1,\ldots,E_m)=\frac{P(H_i)\prod_r P(E_r\mid H_i)}{\sum_j P(H_j)\prod_r P(E_r\mid H_j)}$ |
| Negative evidence | $P(\neg E_r\mid H_i)=1-P(E_r\mid H_i)$ |
| MAP diagnosis | $\hat H=\arg\max_{H_i}P(H_i\mid E_1,\ldots,E_m)$ |

Here H denotes a hypothesis (operating state), E denotes evidence, P(H) is the prior, P(E given H) is the likelihood and P(H given E) is the posterior. The denominator must be positive. The likelihood product assumes conditional independence; unknown signals are not treated as negative evidence.

**Expected outcome:** Informative evidence updates priors and can improve diagnosis. Reversing evidence order preserves the posterior under the stated model. Incorrect priors, likelihoods or independence assumptions can degrade predictive performance.

**Recorded output — individual evidence**

For GPU saturation G and high latency L:

| Mathematical concept | Formula |
| --- | --- |
| Posterior given high latency | $P(G\mid L)=\frac{0.90\times0.10}{0.294}\approx0.3061$ |

The GPU saturation probability rises from a 10% prior to 30.61% posterior. The marginal probability of high latency is 29.4%.

[![Single-signal posterior probabilities](docs/images/p11-bay-single.png)](docs/images/p11-bay-single.png)

**Recorded output — sequential evidence**

| Observation | GPU saturation posterior |
| --- | ---: |
| Prior | 10.00% |
| High latency (+) | 30.61% |
| High GPU utilisation (+) | 80.36% |
| Slow retrieval (−) | 85.70% |
| High network latency (−) | 90.48% |
| LLM errors (−) | **96.47%** |

[![Sequential Bayesian updating](docs/images/p11-bay-seq.png)](docs/images/p11-bay-seq.png)

**Recorded output — diagnostic performance**

| Approach (matched scenario) | Accuracy | Macro F1 | Log loss |
| --- | ---: | ---: | ---: |
| Prior only | 70.01% | 16.47% | 1.0172 |
| Latency only | 75.62% | 28.16% | 0.6644 |
| All evidence | **91.22%** | **80.37%** | **0.2347** |

| All-evidence robustness | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Matched | 91.22% | 80.37% |
| Prior shift | 83.48% | 78.48% |
| Evidence mismatch | 83.56% | 59.88% |

[![Bayesian diagnostic performance](docs/images/p11-bay-perf.png)](docs/images/p11-bay-perf.png)

**Theory versus experiment:** Reversing evidence order produces the same posterior. Combined evidence improves accuracy and macro F1 under matched assumptions, while prior shift and evidence mismatch reduce performance. The mismatch affects both likelihoods and signal dependence.

**Engineering implications:** A probabilistic inference engine can support evidence-based fault diagnosis, but its assumptions and calibration matter. These are synthetic diagnostic experiments, not a deployed agent or confirmed production root-cause system.

<details>
<summary><strong>View Python implementation — Bayesian posterior updates</strong></summary>

Selected excerpt from the executed notebook:

```python
def posterior(obs, p=prior, likelihood=L):
    q = np.array(p,dtype=float).copy()
    for j,value in obs:
        q *= likelihood[:,j] if value else 1-likelihood[:,j]
        q /= q.sum()
    return q
obs = [(0,True),(1,True),(2,False),(3,False),(4,False)]
steps = np.array([prior]+[posterior(obs[:i]) for i in range(1,len(obs)+1)])
labels = ['Prior']+[evidence[j]+(' (+)' if v else ' (-)') for j,v in obs]
display(pd.DataFrame(steps,index=labels,columns=names).round(4))
assert np.allclose(posterior(obs),posterior(obs[::-1]))
```

</details>

## Technology Stack

Python · NumPy · SciPy · Pandas · Scikit-learn · Matplotlib

## Engineering Conclusion

These investigations connect statistical theory with practical AI engineering decisions: reliable evaluation, capacity provisioning, anomaly detection and uncertainty-aware diagnosis. Across all four, the validity of the assumptions and the quality of evidence determine how confidently a statistical result can guide action.

## About This Repository

Public showcase of mathematical foundations and independent research experiments, including selected mathematical formulations, original notebook figures and Python excerpts. The excerpts illustrate actual implementation but are not standalone runnable notebooks; supporting definitions and other stages are omitted. Full notebooks and datasets are not distributed.

[LinkedIn](https://linkedin.com/in/meghana-gandhi24) · [GitHub](https://github.com/meghnagandhi24)
