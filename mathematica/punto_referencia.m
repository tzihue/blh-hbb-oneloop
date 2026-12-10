(* ::Package:: *)
(* ===================================================================
   Punto de referencia (benchmark) para h -> b bbar en el BLH, limite gaugeless.  VERSION 4 (ajuste fino minimo con el potencial completo)
   Convenciones de Bestest_head.nb:  h0 = Cos[alpha] h11 + Sin[alpha] h21,  <h11> = v Sin[beta],
   b y t acoplados a h11  ->  kappa_V = Sin[alpha+beta],  kappa_b = Cos[alpha]/Sin[beta].
   "Gaugeless": g -> 0 solo en los lazos; las masas escalares (que incluyen los terminos
   de Coleman-Weinberg c_G, c_Y) se toman como entradas fisicas (como en PRD 113, 035012).
   Uso:  Get["punto_referencia.m"]; par = parBP[1650.];   (f en GeV; punto central f = 1650)
   =================================================================== *)

(* ---- Entradas del SM ---- *)
vSM  = 246.22;      (* v = (Sqrt[2] GF)^(-1/2) *)
mtIn = 172.5;       (* masa del top *)
mbIn = 4.18;        (* masa del b (usar la misma que en el calculo) *)
mhIn = 125.1;

(* ---- Entradas del BLH ---- *)
fCentral = 1650.;   (* m_T5/3 = y1 f = 1634 GeV > 1630 GeV (CMS 138 fb^-1, arXiv:2611.14335): f minimo con y1 = 0.99 *)
FIn    = 5000.;     (* como en PRD 113, 035012 y CPC 48, 103109 *)
betaIn = 1.30;      (* tan(beta) = 3.60; beta grande reduce Delta_BG (barrido_ajuste.py) *)
y1In   = 0.99;      (* 0 < y_i < 1; y1 grande permite f minimo *)
y2In   = 0.70;      (* y2 menor -> c_F menor; y2 = 0.70 mantiene eps(Tau-T5) ~ 0.02 *)
mA0In  = 1000.;     (* = mH+- a nivel arbol; Delta_BG casi no depende de mA *)
Ksig   = 2;         (* (lambda56+lambda65) = Ksig lambda0, con lambda0 = 2 lambda56 lambda65/(lambda56+lambda65):
                       Ksig >= 2; Ksig = 2 <=> lambda56 = lambda65 = lambda0 <=> lambda_sigma = 0 *)
m4In   = 500.;      (* m_eta0 = m4 (PRD) *)
cY1TeV = 3269.;     (* c_Y a f = 1 TeV (GeV^2), ajustado a m_eta+- del PRD; c_Y ~ f^2 *)
mphiIn = 1500.;     (* phi0, phi+- (c_G > 0 requiere mphi > m4 Sqrt[f^2+F^2]/F); Delta_BG casi no depende de mphi *)
lamIRIn = 10.^-6;   (* regulador IR para G0 y G'0 (GeV^2); repetir con 10^-8 *)

(* ---- y3 a partir de mt:  mt = yt v Sin[beta],  yt^2 = 9 y1^2 y2^2 y3^2/((y1^2+y2^2)(y1^2+y3^2)) ---- *)
ytIn = mtIn/(vSM Sin[betaIn]);
bpA  = ytIn^2 (y1In^2 + y2In^2)/(9 y1In^2 y2In^2);
y3In = Sqrt[bpA y1In^2/(1 - bpA)];
ybIn = mbIn/(vSM Sin[betaIn]);               (* mb = v yb Sin[beta] (sin la correccion O(v^2/f^2)) *)

(* ---- Sector h0-H0 ---- *)
bpCb = Cos[betaIn]; bpSb = Sin[betaIn];
(* VERSION 4: lambda0, alpha y mH0 se obtienen del potencial COMPLETO (con los cuarticos de c_F, c_G, c_Y, m4
   que aparecen al desarrollar en 1/f^2), minimizando V(v1, v2) en ajuste_fino.py con mh = 125.1 GeV, c_S = 0,
   m_eta0 = 500, m_eta+- = Sqrt[m4^2 + 2 cY], m_phi = 1500, F = 5000.  La relacion de dobletes
   lambda0 v^2 = mh^2 (mA^2 - mh^2)/(mA^2 Sin[2b]^2 - mh^2) ya no se usa (daba mh ~ 160 GeV con el potencial completo). *)
lam0In = 1.001829;  alphaIn = 0.2426716;  mH0In = 989.806;
bpX0 = lam0In vSM^2;
BmuIn = (mA0In^2 + bpX0) Sin[2 betaIn]/2;   (* relacion de dobletes (solo informativa); potencial completo: m56^2 = mA^2 Sin[2b]/4 *)
lam56In = Ksig lam0In (1 - Sqrt[1 - 2/Ksig])/2; lam65In = Ksig lam0In (1 + Sqrt[1 - 2/Ksig])/2;
   (* VERSION 3: antes lambda56 = 2 lambda0 (error de un factor 2). Comprobado con sss_potencial.py:
      la relacion de dobletes mh(lambda0) solo se recupera con lambda56 = lambda65 = lambda0. *)
lsigIn = Sqrt[(Ksig - 2)/Ksig]/Sqrt[2];                    (* lambda_sigma (= 0 para Ksig = 2) *)

(* ---- Masas dependientes de f ---- *)
mTauF[f_] := f Sqrt[y1In^2 + y2In^2] +
   9 vSM^2 y1In^2 y2In^2 y3In^2 bpSb^2/(2 f (y1In^2 + y2In^2)^(3/2) (y2In^2 - y3In^2));
mT5F[f_]  := f Sqrt[y1In^2 + y3In^2] -
   9 vSM^2 y1In^2 y2In^2 y3In^2 bpSb^2/(2 f (y1In^2 + y3In^2)^(3/2) (y2In^2 - y3In^2));
mT6F[f_]  := y1In f;                               (* = mT23 = mT2/3 = mT5/3 *)
mSigF[f_] := Sqrt[lam0In Ksig] f;                  (* m_sigma^2 = (lambda56 + lambda65) f^2 a orden dominante
   (sss_potencial.py: m_sigma^2 recibe ademas terminos O(f^2) de m5^2, m6^2; aqui se toma como entrada) *)
mEtapF[f_] := Sqrt[m4In^2 + 2 cY1TeV (f/1000.)^2];
deltaBG = 8.64;      (* ajuste fino de Barbieri-Giudice |dln v^2/dln c_F| con el potencial completo (f = 1650; 6.54 en f = 1435) *)
(* psiF: formula de dobletes (PRD); NO mide el ajuste fino con el potencial completo, usar deltaBG *)
psiF[f_] := 27 f^2/(8 Pi^2 vSM^2 lam0In bpCb^2) y1In^2 y2In^2 y3In^2/(y2In^2 - y3In^2) *
   Log[(y1In^2 + y2In^2)/(y1In^2 + y3In^2)];
(* factor de normalizacion canonica de h0 b bbar a nivel arbol (reescalamiento.m, con lambda_sigma) *)
ghbbF[f_] := Module[{r = mhIn^2/(mH0In^2 - mhIn^2), a = alphaIn, b = betaIn},
   1 + vSM^2/(12 f^2) (Cos[a + b]^2 - 2 r Tan[a] Sin[a + b] Cos[a + b]) -
       lsigIn^2 vSM^2/(2 f^2) (Cos[a - b]^2 - 2 r Tan[a] Sin[a - b] Cos[a - b])];

parBP[f0_] := {
  f -> f0, F -> FIn, v -> vSM,
  y1 -> y1In, y2 -> y2In, y3 -> y3In, yb -> ybIn,
  \[Beta] -> betaIn, \[Alpha] -> alphaIn,
  mb -> mbIn, mt -> mtIn, mT -> mTauF[f0], mT5 -> mT5F[f0], mT6 -> mT6F[f0], mT23 -> mT6F[f0],
  mh -> mhIn, mH0 -> mH0In, mA0 -> mA0In, mHp -> mA0In,
  m\[Phi] -> mphiIn, m\[Eta] -> mEtapF[f0], meta0 -> m4In, m\[Sigma] -> mSigF[f0],
  Subscript[\[Lambda], sigma] -> lsigIn, \[Lambda]56 -> lam56In, \[Lambda]65 -> lam65In,
  mW -> 0, mZ -> 0,                       (* gaugeless *)
  mu2 -> mhIn^2, lamIR -> lamIRIn};

(* ---- Resumen y controles ---- *)
Print["y1, y2, y3 = ", {y1In, y2In, y3In}, "   yt = ", ytIn, "   yb = ", ybIn];
Print["mt (control) = ", 3 vSM y1In y2In y3In bpSb/(Sqrt[y1In^2 + y2In^2] Sqrt[y1In^2 + y3In^2])];
Print["lambda0 = ", lam0In, "  mH0 = ", mH0In, "  alpha = ", alphaIn, "  (pi/2 - beta = ", N[Pi/2 - betaIn], ")",
   "  Bmu = ", BmuIn];
Print["kappa_V = Sin[alpha+beta] = ", Sin[alphaIn + betaIn], "   kappa_b = Cos[alpha]/Sin[beta] = ", Cos[alphaIn]/bpSb];
Print["lambda56 = lambda65 = ", lam56In, "   lambda_sigma = ", lsigIn];
Do[Print["f = ", f0, ":  mTau = ", mTauF[f0], "  mT5 = ", mT5F[f0], "  mT6 = mT2/3 = mT5/3 = ", mT6F[f0],
   "  msigma = ", mSigF[f0], "  meta+- = ", mEtapF[f0], "  Psi = ", psiF[f0],
   "  eps(Tau-T5) = ", vSM^2 y1In^2 y3In^2/(f0^2 (y2In^2 - y3In^2)), "  ghbb = ", ghbbF[f0]],
  {f0, {1435., 1600., 2000.}}];   (* lambda0, alpha, mH0 fijos: calculados para f = 1435 *)
