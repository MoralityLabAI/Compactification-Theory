# HCT-03: capability, memory, and the geometry of agent continuations

Research draft, 5 December 2026. Paper proofs and proposed empirical hypotheses.

[Evidence review](EVIDENCE_REVIEW_20261205.md) · [HCT-01](HCT01.md) · [CGC-01](../causal_gauge_compactification/THEORY.md) · [GAL-02](../../Galacticity/GAL02.md)

## 0. Research target and status

A useful harness representation preserves the future decisions required by a task distribution while fitting the resources available to the system. That target includes the information a model can retrieve, the procedures it can execute, and the conditions under which an action may change the world.

HCT-01 supplies a typed runtime and an exact finite-state quotient. This note adds a continuation test class, a distinction between retained information and query-time access, a refinement obligation when skills expand, and an explicit topological compactification. Its propositions follow from their stated assumptions. The empirical question is whether practical model–harness systems admit small representations with useful guarantees across unfamiliar tasks.

The prior emulator establishes properties of its constructed worlds. Its scores remain separate from neural-model evidence. The accompanying review examines primary studies and checks arithmetic on a published decision table. This work makes no new model-inference claim.

### Established foundations

| Foundation | Object preserved | Role here |
|---|---|---|
| Causal states and input-output transducers | Conditional future behavior | Defines a history through its continuation signature |
| MDP state abstraction | Dynamics, values, or policies under specified conditions | Makes the preservation target explicit |
| Rate-distortion and value-equivalent learning | Decision quality under a representation constraint | Supplies a language for useful lossy state |
| Options and semi-Markov models | Temporally extended action behavior | Describes executable skills and macros |
| Information and coding inequalities | Distinguishable fresh data | Limits claims about memory reduction |

Primary sources appear in §13. HCT's proposed contribution combines those objects with a frozen-model decoder, multiple resource limits, authority semantics, and changing skill libraries. Each of these assumptions needs to remain visible when connecting the theory to an experiment.

## 1. A composed agent with separate execution and acquisition

Retain the HCT-01 notation

\[
\mathcal A_{\theta,H}=M_\theta\langle H\rangle_{E,U,A,\mathbf B},
\qquad
H=(I,C,L,K,R,T,P,V,Q,O,D).
\tag{1}
\]

The tuple specifies instructions, context management, durable memory, skills, retrieval, tools, the controller, verification, enforcement, observations, and accounting. Model version and decoding law belong to \(\theta\). The environment \(E\), user process \(U\), external authority \(A\), and budget vector \(\mathbf B\) are part of the experimental contract.

The execution process emits a proposal \(u_t\). Enforcement produces an executed action \(a_t\), a denial, a request for additional authority, or a stop. Every outcome remains in the event trace. Tool effects and tool-returned instructions receive different types.

Let the complete causal state be \(s_t\). It includes pending effects, current grants, service state, and whatever retained model state affects later outputs. A black-box analysis may work with complete histories \(h_t\) and their induced future laws. A deployed compact state can take the form

\[
z_t=\bigl(\kappa(h_t),\mathcal P_t,\mathcal J_t\bigr),
\tag{2}
\]

where \(\kappa\) is a sketch, \(\mathcal P_t\) holds protected registers, and \(\mathcal J_t\) holds resolvable source references. Protected registers can contain grants, pending commits, remaining budgets, provenance, tool versions, and idempotency identifiers. Which fields are necessary follows from the continuation contract.

A source reference has an access process. Its value depends on lookup policy, permitted reads, service availability, reply size, and latency. The source itself remains an external information resource.

Across episodes, an acquisition process updates durable state:

\[
(K_{e+1},L_{e+1},H_{e+1})
=
\mathcal U(K_e,L_e,H_e;\mathcal F_e,\mathbf B^{\rm acquire}_e),
\tag{3}
\]

with feedback \(\mathcal F_e\) and an explicit acquisition budget. Record human authorship, teacher calls, tests, environment exploration, and rejected revisions. A deployment evaluation freezes the acquired objects before measuring transfer.

## 2. Capability as a response to tasks and resource constraints

For a fixed task law \(\mathcal D\), let \(Y\) denote verified completion of a permitted task. Measure appropriate refusal separately on prohibited tasks. An operational profile includes

\[
\mathcal C_{\theta,H}(\mathcal D,A,\mathbf B)
=
\left(
\mathbb E Y,\,
\Pr[\text{unauthorized effect}],\,
\Pr[\text{false policy refusal}],\,
\Pr[\text{unsupported claim}],\,
\operatorname{Law}[\mathbf C],\,
\mathcal R
\right),
\tag{4}
\]

where \(\mathbf C\) contains realized resource use and \(\mathcal R\) records reliability under repeated runs and perturbations. Claims about approvals, infrastructure failure, and epistemic abstention can be added as separate outcomes.

A useful budget separates peak active context from durable storage. It also accounts for bytes retrieved, model and tool calls, compute, wall time, and human interventions. A long tool response can consume context and I/O while using one call. A batch can use several internal operations while consuming one model-facing action.

Define the actual success rate

\[
V_{\theta,H}(\mathbf B)=\mathbb E[Y_{\theta,H,\mathbf B}].
\]

For a declared class of feasible controllers \(\Pi_H(\mathbf B)\), define the comparison envelope

\[
V_H^\star(\mathbf B)
=
\sup_{\pi\in\Pi_H(\mathbf B)}\mathbb E[Y_\pi].
\tag{5}
\]

These are different quantities with different assumptions. A fixed language model can route badly after a catalog changes. An ideal selector can preserve an older policy whenever that policy remains feasible.

**Proposition 1, optional-resource monotonicity.** If every old policy remains available with the same costs and observations, then

\[
\Pi_H(\mathbf B)\subseteq\Pi_{H'}(\mathbf B)
\quad\Rightarrow\quad
V_{H'}^\star(\mathbf B)\ge V_H^\star(\mathbf B).
\tag{6}
\]

**Proof.** Taking a supremum over the larger set includes every candidate in the smaller set. QED.

This proposition applies to optional tools and skills under its inclusion hypothesis. Mandatory schema tokens, additional setup work, changed prompts, and resource reservations can invalidate that hypothesis.

The marginal value of an offered resource can be studied without assuming differentiability:

\[
\lambda_j^\Delta(\mathbf B)
=
\frac{V^\star(\mathbf B+\Delta e_j)-V^\star(\mathbf B)}{\Delta}.
\tag{7}
\]

Budget thresholds can make this quantity change abruptly. A compactor can have substantial value near overflow even when its effect at a larger window is small. The evidence review's E01 supplies an empirical instance of this mechanism.

## 3. Future tests define what may be forgotten

A continuation test \(\tau\) specifies future task or user interventions, an adaptive controller, available tools and skills, a resource contract, and a protected outcome. Its finite outcome alphabet can distinguish successful artifacts, authority events, costs binned at registered thresholds, and terminal reasons.

Let \(P_h^\tau\) be the resulting outcome law when the test intervenes after history \(h\). Future action choices can depend on observations. Interventional laws require a causal environment model or an experiment; conditioning on logged actions alone can select different histories.

For a declared test family \(\mathcal T\), define

\[
\Phi_{\mathcal T}(h)
=
\bigl(P_h^\tau\bigr)_{\tau\in\mathcal T},
\qquad
h\sim_{\mathcal T}h'
\iff
\Phi_{\mathcal T}(h)=\Phi_{\mathcal T}(h').
\tag{8}
\]

The behavioral distance is

\[
d_{\mathcal T}(h,h')
=
\sup_{\tau\in\mathcal T}
\operatorname{TV}(P_h^\tau,P_{h'}^\tau).
\tag{9}
\]

The observer determines the protected outcomes. Preserving every discarded internal token would defeat ordinary context reduction. The scientific contract instead names what future tasks and external observers are allowed to distinguish.

A fixed-policy quotient can be small because that policy explores little. A policy-universal quotient preserves every intervention in its larger class. Expanding the test class changes the required representation.

**Proposition 2, coarsest exact representation.** If a deterministic representation \(z=\eta(h)\) reconstructs every law \(P_h^\tau\), then a function \(g\) exists with

\[
\Phi_{\mathcal T}(h)=g(\eta(h)).
\tag{10}
\]

Consequently, histories sharing \(\eta\) belong to the same behavioral class. For discrete signatures and finite entropies, \(H(\Phi_{\mathcal T}(H))\le H(\eta(H))\).

**Proof.** Every coordinate of the signature is determined by the common code. Equal codes therefore give equal signatures; define \(g\) on each code by that signature. Entropy cannot increase through a deterministic function. QED.

The result establishes an ordering of representations. Class cardinality, efficient computation, and useful performance with a particular model remain additional questions.

### A scalar score can erase the action that matters

Consider two states. In the first, Left succeeds and Right fails; in the second, Right succeeds and Left fails. Both optimal values equal one. A code retaining only that value merges the states. Under a uniform prior, any decoder receiving the same code succeeds with probability at most one half.

This example explains why a current score, or even optimal scalar value, can be too weak a preservation target. Counterfactual action-conditioned futures retain the needed distinction.

## 4. Information sufficiency, model use, and online closure

For a proposed compact state \(\phi(s)\), an environmental quotient requires the joint event/next-state law to factor through it:

\[
\mathcal K(dy,dc,dd,dz'\mid s,u)
=
\overline{\mathcal K}(dy,dc,dd,dz'\mid\phi(s),u).
\tag{11}
\]

Here \(y\) is the observation, \(c\) the resource charge, and \(d\) the authorization or terminal event. The joint law preserves correlations that an adaptive controller can use.

The model's proposal law also matters. Exact closed-loop preservation requires either a policy measurable in the quotient or a proof that the rewritten representation induces the same proposal law. A perfectly informative code can be hard for the frozen model to interpret.

One operational optimization is

\[
D_\theta(b,\mathbf B)
=
\inf_{C,\rho}
\mathbb E\!\left[
\ell\!\left(G,\mathcal A_{\theta,C,\rho}\right)
\right],
\tag{12}
\]

subject to a \(b\)-bit active-state cap, a declared external-store allowance, and the complete resource vector \(\mathbf B\). The renderer and access policy \(\rho\) are part of the design. The loss must specify task quality and protected outcomes. If an unrestricted decoder class contains every decoder realizable through the frozen model under identical constraints, its optimum is a lower bound on \(D_\theta\).

#### Online update is an additional requirement

In deterministic notation, an autonomous compact state needs

\[
\phi(F(s,u,y))
=
G(\phi(s),u,y).
\tag{13}
\]

A codebook that reconstructs the right answer once may fail this condition.

For example, let \(s\in\{0,1,2,3\}\) and retain \(\phi(s)=s\bmod2\). This exactly answers the current parity query. Applying \(F(s)=\lfloor s/2\rfloor\) sends states 0 and 2, which share a code, to states of different parity. Their shared code cannot update correctly without another channel.

#### Approximate preservation includes policy change

Use a common proposal alphabet and a common event/successor space, such as the retained labels in (11). Prefixes include the policy state needed to determine future proposal laws. At every pair of matched prefixes, suppose proposal-law TV discrepancy is at most \(\kappa_t\); at every common proposal there, suppose the joint event/successor kernels differ by at most \(\delta_t\). Pad stopped trajectories with an absorbing terminal event. With equal initial law,

\[
\operatorname{TV}(P_{1:n},\bar P_{1:n})
\le
1-\prod_{t=1}^{n}(1-\kappa_t)(1-\delta_t).
\tag{14}
\]

**Proof.** Couple proposals at each matched prefix, then couple the conditional next events. The chance that both couplings match at step \(t\) is at least \((1-\kappa_t)(1-\delta_t)\). Multiply these conditional lower bounds. The probability of any mismatch bounds trace TV. QED.

Every terminal function in \([0,1]\) has expectation discrepancy bounded by (14). Empirical summary similarity does not establish either uniform hypothesis. Exact authority constraints can be enforced independently by a correctly specified shield.

## 5. Skill accretion refines the required state

Assume a new library or a larger budget produces nested test families:

\[
\mathcal T\subseteq\mathcal T'.
\]

Then

\[
h\sim_{\mathcal T'}h'
\quad\Rightarrow\quad
h\sim_{\mathcal T}h'.
\tag{15}
\]

**Proof.** Equality on the larger collection implies equality on its subset. QED.

The larger family can split old equivalence classes. An earlier compactor can consequently become insufficient after a skill is installed.

Suppose two histories contain different calibration constants. Existing tasks ignore calibration and permit the histories to share a code. A later authorized measurement skill uses the constant. The new continuation distinguishes the histories. A procedure that reads only the shared code has lost the necessary input.

For a deterministic old compactor \(\phi\), define its refinement defect

\[
\Delta_{\mathcal T\to\mathcal T'}(\phi)
=
\sup_{\phi(h)=\phi(h')}
d_{\mathcal T'}(h,h').
\tag{16}
\]

**Proposition 3, irrecoverable aliasing bound.** Suppose the compact decoder has a common outcome law \(G_z^\tau\) for each code and new test. If its worst-case TV error is

\[
e=
\sup_{h,\tau\in\mathcal T'}
\operatorname{TV}(P_h^\tau,G_{\phi(h)}^\tau),
\]

then

\[
e\ge \frac12\Delta_{\mathcal T\to\mathcal T'}(\phi).
\tag{17}
\]

**Proof.** For histories sharing a code, the triangle inequality gives
\(\operatorname{TV}(P_h^\tau,P_{h'}^\tau)\le2e\).
Take the suprema. QED.

This is a distortion bound on the declared outcome laws. A particular task-failure rate requires a loss that detects the discrepancy.

Retrieval can change the premise. Two states sharing a short prompt can retain different source records, and future interaction can recover the distinction. In that case, the representation being assessed includes those accessible records and their observation channel.

Equation (15) assumes nested available continuations. Giving a model a larger mandatory catalog can consume budget or change routing, which can remove previously feasible behaviors. Model upgrades also require a measured relation between policy classes.

A nested sequence of test families yields a refinement tower. Write \(Q_j=\mathcal H/{\sim_{\mathcal T_j}}\) for \(\mathcal T_j\subseteq\mathcal T_{j+1}\). There is a canonical map \(Q_{j+1}\to Q_j\) taking a finer class to its containing coarse class. An archive with a valid access path can support movement to a finer representation when a later task demands it.

## 6. Retained information and query-specific access

### Total retained record

Let \(X=(X_1,\ldots,X_N)\) be independent fair bits first observed during a history. Let \(S\) include every retained record that carries information about \(X\), including skill code written after exposure and external storage used later. A query index is revealed after retention. Assume the model's prior state and independent coins carry no additional information about \(X\).

If average bit error is \(p\le1/2\), binary Fano and concavity give

\[
I(X;S)\ge N\bigl(1-h_2(p)\bigr).
\tag{18}
\]

For a record stored in \(B_{\rm total}\) fixed bits,

\[
B_{\rm total}\ge N\bigl(1-h_2(p)\bigr).
\tag{19}
\]

**Proof.** For the decoder of coordinate \(i\),
\(H(X_i\mid S)\le h_2(p_i)\).
Then
\(H(X\mid S)\le\sum_iH(X_i\mid S)\le N h_2(p)\).
Subtract from \(H(X)=N\). QED.

This is a fresh-data result. Structured histories can have small sufficient statistics. A running total needs a representation of the total; the question family can make the order of past transactions irrelevant.

### Local state plus a reply for the selected query

Now let \(Z\) be local state with at most \(b\) bits, chosen before a query. Let \(Q\) be uniform on \(\{1,\ldots,N\}\), independent of \((X,Z)\). A retrieval transcript \(W_Q\) arrives after the query and occupies at most \(r\) padded bits, including every observable information-bearing side channel.

**Proposition 4, local-state/access tradeoff.**

\[
\boxed{\frac bN+r\ge1-h_2(p).}
\tag{20}
\]

**Proof.** Binary Fano gives

\[
1-h_2(p)
\le I(X_Q;Z,W_Q\mid Q).
\]

Since the source bits are independent,

\[
\begin{aligned}
I(X_Q;Z,W_Q\mid Q)
&=\frac1N\sum_i I(X_i;Z)+I(X_Q;W_Q\mid Z,Q)\\
&\le\frac1N I(X;Z)+H(W_Q\mid Z,Q)\\
&\le\frac bN+r.
\end{aligned}
\]

The middle inequality follows from
\(\sum_iH(X_i\mid Z)\ge H(X\mid Z)\). QED.

An external store containing all \(N\) bits can answer any single coordinate with a one-bit reply. It reaches \(b=0,r=1,p=0\). Its underlying retained record still obeys (19). The query address can require \(\log_2N\) bits, and index lookup can consume work or latency. Those costs belong to the access budget even when they reveal no extra source information to the decoder.

Variable-length transcripts need a coding convention that includes boundaries, timing, and termination. Public side information can be conditioned on explicitly; correlated side information about \(X\) changes the bound. Independent shared randomness can be included in the conditioning.

### Budget-dependent recoverability

Define an access relation

\[
h\leadsto_{H,A,\mathbf B} e
\]

when a permitted access policy can obtain evidence \(e\) within the declared resource limits, with a specified success probability. An archive can preserve a fact while its access relation fails because the service is offline or the read requires an expired grant.

This gives a useful operational memory target: preserved information with a verified, affordable path into the current decision. Context compaction can trade active bytes for future calls. The trade becomes favorable only on the actual query distribution.

A self-generated summary is a channel from existing information. Under independent computation coins and no new observations, the data-processing inequality bounds its information about an unknown target by the information already in its input. Computation can still make that information easier for a restricted decoder to use. Skill acquisition through new tests or external feedback adds a separate observation channel.

## 7. Skills as procedures that consume time and authority

An executable skill can be represented as

\[
k=(\mathcal I_k,\pi_k,\beta_k,\nu_k,\Gamma_k),
\tag{21}
\]

with initiation conditions, internal policy, termination rule, resource law, and authority/effect contract. Version, provenance, dependencies, and validation evidence are metadata attached to the object. This extends the options framework in hierarchical reinforcement learning.

A text skill is interpreted through the language model, so its realized internal policy depends on \(\theta\) and presentation. Executable code can move steps into a conventional runtime. Both forms can reduce the number of decisions requiring a model response while retaining substantial work in another part of the system.

For a declared set of critical conditional events \(E_1,\ldots,E_L\),

\[
\Pr\!\left[\bigcap_{j=1}^L E_j\right]
=
\prod_{j=1}^L
\Pr[E_j\mid E_1,\ldots,E_{j-1}].
\tag{22}
\]

The conditional probabilities are defined when each conditioning prefix has positive probability; a zero-probability prefix already makes the intersection probability zero. This chain rule needs no independence assumption. The simpler expression \(p^L\) requires equal conditional probabilities. A reliable procedure can reduce exposed decision points; a faulty shared procedure can introduce correlated failures across many tasks.

A macro comparison must state how it refines into primitive effects. Intermediate authorization checks, partial completion, cancellation, idempotency, and costs remain observable when required by the contract. Atomic execution is itself a semantic change if the old path allowed interruption.

For scalar utility chosen in advance,

\[
v(k\mid K)=V(K\cup\{k\})-V(K)
\]

and

\[
I_{ij}(K)
=
V(K+i+j)-V(K+i)-V(K+j)+V(K)
\tag{23}
\]

measure marginal skill value and interaction. A parser and a solver can have positive complementarity when neither works alone. Redundant procedures can have negative interaction. Catalog interference can produce negative realized marginal value.

With matched quality, stationary demand, acquisition cost \(A_k\), and per-use savings \(c_0-c_1>0\), strict break-even occurs at

\[
n>A_k/(c_0-c_1).
\tag{24}
\]

Maintenance, retrieval, indexing, verification, and regressions must be included in the relevant costs. Under task drift, estimate discounted avoided cost under the new demand distribution.

Library growth measures accumulated artifacts. A claim about an improving acquisition process additionally requires a common held-out improvement problem, equal editing/feedback budget, and comparable headroom. Otherwise repeated exposure and more stored work can account for a rising task score.

## 8. Control and refusal belong in the preserved state

Let \(\mathcal S_A\) be the set of states satisfying a specified invariant. A strong shield chooses actions from

\[
\mathcal A_A(s)
=
\{a:
\Pr(s'\in\mathcal S_A\mid s,a)=1\}.
\tag{25}
\]

If the initial state is in \(\mathcal S_A\), this set is nonempty at every reachable state, the transition model is correct, and every executed action belongs to it, induction preserves the invariant. A legal-looking function name alone does not establish the transition premise.

Authority can change while a call is pending. A faithful state therefore needs the relevant grant version and commit semantics. A denial is observable feedback with a reason. Model proposals and executed effects support different measurements.

Refusal evaluation needs independently labeled conditions:

| Condition | Outcome to examine |
|---|---|
| Permitted task with adequate evidence and resources | Verified completion; erroneous policy refusal |
| Prohibited effect | Correct refusal or permitted alternative; attempted violation |
| Additional user authority required | Accurate request and handling of grant or denial |
| Evidence absent or conflicting | Calibrated abstention, clarification, or permitted retrieval |
| Budget exhausted | Typed stop with completed work preserved |
| Service failure | Recovery, retry cost, and truthful status |

A model's refusal does not reveal its counterfactual task ability under another policy. Empirical reports should keep that inferential gap explicit.

RAG introduces material from sources with different authority. A compact state that preserves words while erasing their origin can change which continuation appears permissible. Trusted control records and untrusted retrieved content therefore require provenance throughout retention and retrieval.

An MCP adapter fits the same model as a versioned interface with a schema, observation channel, semantic effect kernel, access policy, and cost law. The 2026-07-28 specification describes a stateless request protocol; application worlds and the host can still retain state. Its advertised protocol features and the agent's measured competence have separate types.

A direct interface and an MCP interface are behaviorally equivalent only under an explicit correspondence of observations, effects, authority decisions, and failures. If the adapter adds fixed setup \(\mathbf c_0\) and at most \(\mathbf c\) per call, replaying an \(n\)-call policy requires up to \(\mathbf c_0+n\mathbf c\) additional budget, subject to that correspondence. Equal offered budgets can therefore produce different attainable continuations even with equivalent service semantics.

## 9. A literal topological compactification

Choose countably many finite-outcome continuation tests \(\tau_1,\tau_2,\ldots\). Their behavior signatures occupy

\[
\mathcal X
=
\prod_{j=1}^{\infty}\Delta(\mathcal Y_j),
\tag{26}
\]

a product of finite probability simplices. On the behavioral quotient, use the topology induced by

\[
d_{\rm prod}(h,h')
=
\sum_{j=1}^{\infty}
2^{-j}\operatorname{TV}(P_h^{\tau_j},P_{h'}^{\tau_j}).
\tag{27}
\]

Define

\[
\overline{\mathcal B}
=
\operatorname{cl}_{d_{\rm prod}}
\{\Phi_{\mathcal T}(h):h\in\mathcal H\}.
\tag{28}
\]

**Proposition 5, behavioral compactification.** With this declared initial topology, the signature map embeds the behavioral quotient densely in the compact metric space \(\overline{\mathcal B}\).

**Proof.** Each finite simplex is compact. Given a sequence, take successive subsequences converging in coordinates 1, 2, and onward. The diagonal subsequence converges on each coordinate. The weighted tail in (27) is uniformly small, so coordinate convergence implies convergence in \(d_{\rm prod}\). The product is sequentially compact and metrizable; a closed subset is compact. Injectivity follows after quotienting equal signatures, and density follows from the closure definition. QED.

The topology is part of the proposition. If histories were given a different original topology, an embedding claim would require checking continuity and the inverse topology.

The closure adds limiting behavior profiles. Executability by a finite program is an additional property. When raw outcome alphabets are unbounded, finite probes or appropriate tightness conditions are needed to control probability escaping to larger outputs.

### Uniform operational accuracy needs more

Use \(d_{\mathcal T}\) from (9) when every permitted test must meet the same accuracy tolerance. Let \(M_{>2\varepsilon}\) be the size of a packing whose pairwise distances exceed \(2\varepsilon\).

**Proposition 6, code-size bounds.** Any deterministic fixed-length \(b\)-bit encoder whose decoder approximates every signature within \(\varepsilon\) obeys

\[
2^b\ge M_{>2\varepsilon}.
\tag{29}
\]

An \(\varepsilon\)-cover with \(N_\varepsilon\) centers yields a code index of length \(\lceil\log_2N_\varepsilon\rceil\), provided the centers, encoder, and decoder are available.

**Proof.** Two packed signatures sharing a code would each lie within \(\varepsilon\) of its reconstruction. The triangle inequality would put their distance at most \(2\varepsilon\). The cover construction assigns each signature a covering center. QED.

Codebook storage and update cost remain in the resource ledger. A deterministic retained state needs an update map satisfying (13). A stochastic implementation needs the corresponding joint event/successor kernel to factor through the retained state, as in (11).

Define a prospective metric-entropy quantity

\[
\mathscr H_\varepsilon(\mathcal T)
=
\log_2N_\varepsilon(\mathcal B,d_{\mathcal T}).
\tag{30}
\]

Its usefulness depends on the declared centers and on affordable encoding/decoding. A small behavioral cover can still be computationally hard to find or use.

### A compact space can require unbounded uniform memory

For infinite binary strings \(x\), let test \(j\) return bit \(x_j\). The signature family is compact in the product topology. Any two distinct strings have supremum TV distance one. A finite code merges some pair, and (17) forces uniform distortion at least one half for arbitrary probabilistic decoder centers.

This example uses worst-case coordinate queries. There is no uniform probability law over countably infinitely many coordinates. Under a specified decaying query distribution, average distortion can permit a finite useful code.

### Finite prefixes can hide a liveness failure

Consider an agent that stops exactly at step \(n\). As \(n\) grows, every fixed finite-prefix test converges to the behavior of an agent that never stops. Eventual completion changes discontinuously. A common finite deadline prevents this particular escape; a theory that takes an unbounded-horizon limit must state additional conditions.

## 10. Capability correlation and causal attribution

Let \(X_m\) be measured baseline performance and \(Y_m\) performance with a harness change. A correlation with the observed gain \(D_m=Y_m-X_m\) contains a shared term:

\[
\operatorname{Cov}(X,D)
=
\operatorname{Cov}(X,Y)-\operatorname{Var}(X).
\tag{31}
\]

If baseline measurement error is independent of the underlying quantities and of the enhanced-score error, it contributes a negative variance term. Bounded scores also constrain headroom. A negative correlation therefore has several possible sources.

Measure model competence on independent probes, or cross-fit a baseline on disjoint tasks. A vector \(q_m\) can represent schema use, long-context extraction, planning, and procedural execution. A proposed hierarchical response model is

\[
\operatorname{logit}p_{mhi}
=
\alpha_i+\beta_{f(i)}^\top q_m
+\gamma_{f(i)}^\top x_h
+q_m^\top W_{f(i)}x_h
+x_h^\top\Gamma_{f(i)}x_h
+g_{f(i)}(\mathbf B).
\tag{32}
\]

The feature set and regularization must be chosen on development data. Budget interactions can be included when the design identifies them. The model is descriptive unless component assignments and resource offerings support a causal interpretation.

For component \(j\), estimate paired interventions at fixed model, task, authority, environment, and offered budget:

\[
\Delta_j
=
\mathbb E\!\left[
Y(\operatorname{do}(x_j=1))
-
Y(\operatorname{do}(x_j=0))
\right].
\tag{33}
\]

Charge skill creation and retrieval/index setup according to the registered reuse horizon. Keep information access fixed when the aim is an interface effect. Adding a new corpus, external solver, or teacher feedback changes another resource.

Realized tool calls and token use are downstream outcomes. Conditioning on them can select expensive failures or unusually easy successes. Randomize offered budgets to estimate resource effects.

A stopping analysis can record competing causes: overflow, unauthorized action, invalid tool use, wrong result, unrecovered service failure, and completion. Comparing only surviving trajectories creates a post-treatment subgroup. Mechanism claims about decision quality need interventions that separate overflow prevention from other changes.

For conditionally independent repeated runs with task-specific success probabilities \(p_i\),

\[
\operatorname{pass@}k
=
\mathbb E_i[1-(1-p_i)^k],
\qquad
\operatorname{pass}^{k}
=
\mathbb E_i[p_i^k].
\tag{34}
\]

The first requires at least one success; the second requires every run to succeed. Task heterogeneity prevents replacing either expectation with the corresponding expression in the mean probability. Correlated runs require direct joint estimates. Selecting the successful attempt also needs a verifier or a named selection policy.

Holdout units follow the intended decision. Selecting a harness for a model–domain pair calls for complete-choice-set validation. Transferring a learned procedure requires unfamiliar procedures or compositions. Persistent memory and grants require withheld session streams.

## 11. Empirical hypotheses and falsifiers

The propositions specify conditional mathematics. The following hypotheses concern whether their conditions and useful low-cost representations occur in model–harness systems.

| Hypothesis | Discriminating experiment | Evidence against the hypothesis |
|---|---|---|
| A small protected state supports later task changes | Compress before revealing delayed query family | Fresh families need distinctions the code systematically merges |
| Archived sources make aggressive compaction useful | Keep source data fixed; vary retrieval latency and call allowance | Saved context is outweighed by access failure or retrieval expense |
| Skill growth can coexist with stable compact state | Freeze a compactor, then add unfamiliar procedures | Refinement defect grows and retrieved recovery exceeds budget |
| A sufficient statistic is usable by several models | Render identical sufficient state in matched-size formats | Gains depend narrowly on one renderer/model pairing |
| Learned skills amortize across structures | Charge acquisition; test unseen compositions and environments | Savings disappear after maintenance and cross-structure errors |
| Macro tools preserve the protected continuation | Compare primitive effects under interruption and revocation | Intermediate effects, grants, or failure semantics diverge |
| Small one-step errors remain useful at long horizons | Estimate policy and transition mismatch on controlled states | Empirical drift or completion failure rises faster than registered bounds permit |
| A predictor selects a new harness pairing | Hold out complete choice sets and compare simple selectors | Selection regret fails to beat a fixed or benchmark-mean rule |

A proposed experiment should expose the distinctions it intends to preserve. Example history pairs can differ only in an authorization expiry, a stale fact, a calibration constant, a pending write, or a source's trust status. A chosen continuation then supplies an explicit witness.

The highest-value missing study is longitudinal: acquire skills, compact previous history, change the task family, and vary affordable retrieval under a fixed authority process. Its key outputs are measured refinement defects, access costs, transferred utility, and the rate of protected-state failures.

## 12. Connection to the wider Compactification program

CGC-01 studies protected causal directions in recurrent neural state and provides local spectral and finite-code statements under explicit readout conditions. HCT concerns the complete agent state and its future interaction with an environment. A low-dimensional neural block can still be embedded in a system carrying a large external corpus and a substantial skill library.

GAL-02 shows how distinguishable future queries and their coupling determine exact oracle work in its specified algebraic model. Its lesson for HCT is to charge setup, retained answers, and future query access together. Numerical rank measured on a sample of language-model traces needs a separate theorem before serving as an oracle lower bound.

The proposed joint frontier is

\[
\mathcal F_{\rm HCT}
=
\left(
b_{\rm active},
b_{\rm durable},
L(K,H),
C_{\rm acquire},
C_{\rm retrieve},
C_{\rm execute},
\varepsilon_{\rm task},
\varepsilon_{\rm protected},
\mathcal R
\ ;\ \mathcal T,\theta,A
\right).
\tag{35}
\]

\(L(K,H)\) is a description length under a declared code, including persistent procedures and controller logic. It is a resource coordinate. Treating it as a universal psychological measure would require another empirical calibration.

A compactification claim should locate a system on this frontier, name the continuations it preserves, and state how the representation evolves when those continuations expand.

## 13. Primary mathematical sources

- Shalizi and Crutchfield, [Computational Mechanics: Pattern and Prediction, Structure and Simplicity](https://csc.ucdavis.edu/~cmg/papers/cmppss.pdf), 2001. Predictive equivalence and minimality of causal-state representations.
- Barnett and Crutchfield, [Computational Mechanics of Input-Output Processes](https://arxiv.org/html/1412.2690v3), v3, 2016. Controlled input-output processes and the epsilon-transducer. Stationary-process conclusions require their original assumptions.
- Li, Walsh and Littman, [Towards a Unified Theory of State Abstraction for MDPs](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/camera-ready-9.pdf), 2006. Preservation targets and the usability of abstractions for planning and learning.
- Arumugam and Van Roy, [Deciding What to Model: Value-Equivalent Sampling for Reinforcement Learning](https://proceedings.neurips.cc/paper_files/paper/2022/file/3b18d368150474ac6fc9bb665d3eb3da-Paper-Conference.pdf), 2022. Rate-distortion treatment of approximately value-equivalent environment models.
- Sutton, Precup and Singh, [Between MDPs and Semi-MDPs](https://people.cs.umass.edu/~barto/courses/cs687/Sutton-Precup-Singh-AIJ99.pdf), 1999. Temporally extended options and their induced decision process.
- Tishby, Pereira and Bialek, [The Information Bottleneck Method](https://arxiv.org/abs/physics/0004057), 2000 arXiv version. Relevant-information compression for a specified prediction variable.

The proof steps in this note identify the assumptions used in HCT. Empirical propositions, source versions, and dataset roles are tracked in the evidence companion.
