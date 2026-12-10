(* ::Package:: *)
(* =====================================================================================
   vertices_gaugeless.m  --  correccion a un lazo de h0 -> b(p1) bbar(p2) en el BLH
   (limite gaugeless, sigma propagante con lambda56 = lambda65, G' sin masa).
   Esquema: masas y campos externos on-shell (Denner), tadpoles de Denner (dt = -T: sin diagramas
   de tadpole), kappa_b = Cos[alpha]/Sin[beta] en MS-bar (absorbe d alpha, d beta, d v, d f).

   Estrategia: cada topologia se calcula UNA vez con acoplamientos genericos (FeynCalc, TID,
   PaVeReduce -> A0, B0, C0) y despues se suma numericamente sobre todas las reglas:
     reglas_vertices_gaugeless.m  (vFS: FFS, FFSS, FFSSS;  vSSS: SSS del potencial)
     sigma_propaga/SSSd_gq.m      (SSSdLista: SSS derivativos con G')
     punto_referencia.m           (punto de referencia v4)
   Las funciones A0, B0, C0, DB0 se evaluan con integrales de Feynman propias (sin LoopTools),
   con Delta = 1/eps - gamma + log(4 pi) separado: cada resultado es  polo*DeltaUV + finito.

   Topologias (iM = ubar(p1) i (FL PL + FR PR) v(p2)):
     T1  triangulo F S F  (h0 en la linea fermionica)
     T2  triangulo S F S  (h0 en la linea escalar; SSS potencial + derivativo)
     T3  burbuja FFSS(h0 S; b X) + FFS en una pata (dos ordenamientos)
     T4  burbuja FFSS(b b; S1 S2) + SSS(h0 S1b S2b)
     T5  seagull FFSSS(b b; h0 S Sbar)
   Contraterminos: dmb/mb, dZb^{L,R} (on-shell), dZh = -Re Sigma'_hh(mh^2) (fermiones con Nc = 3,
   escalares SSS, cuarticos derivativos NO incluidos aqui: ver polos_vertice.py), d kappa_b = polo puro.
   NO incluido: mezcla h-H (dZ_Hh), que es PL = PR y se trata aparte.

   Control: el polo de (vertice + CT) debe ser PL = PR y proporcional al arbol (comparar con
   polos_vertice.py, que da  polo/arbol = 15.53 (f = 1435) en unidades de Delta/16pi^2, sin los
   cuarticos derivativos de dZh: 15.53 - 0.5*0.0795).
   Goldstones: masa reguladora lamIR (GeV^2) para G0, G+-, G'; repetir con lamIR -> lamIR/100.
   ===================================================================================== *)
Print["vertices_gaugeless.m  version 10 (2026-12-07): reglas a TODO ORDEN en v/f (motor numerico de todo_orden/), esquema G_F + alpha, beta on-shell"];
(* v10: las reglas (Yukawas FFS/FFSS/FFSSS, SSS de potencial + derivativos, cuarticos derivativos, masas) ya NO vienen
   de la expansion O(v^2/f^2): se leen, numericas y por punto calibrado (v_W, mt, mb, mh, mA), de
   reglas_v10/reglas_f<f>.m, generadas por todo_orden/exporta_v10.py.  Las topologias genericas son las de v9.
   Esquema de f (ver todo_orden/todo_orden.pdf):  A = el de v9 (f se renormaliza con el Goldstone, delta f/f = delta v_W/v_W),
   B = f en MS-bar sin contratermino.   En el termino de v_W:  A: (c_v + c_f) dv/v,  B: c_v dv/v   (v9 usaba c_v = -1, c_f = 0).
   dln(g/mb)/dbeta = c_b a vW y angulos CP-par fijos (polo_todo.py).  Se anade la mezcla h-sigma (dZ_sig h, simetrica). *)
If[$FrontEnd === Null, $FeynCalcStartupMessages = False];
<< FeynCalc`;
SetDirectory[If[$InputFileName =!= "", DirectoryName[$InputFileName], NotebookDirectory[]]];

Get["punto_referencia.m"];
(* reglas a todo orden: se cargan en calcula[] (una por f).  cuartN[{i,j}] = {{s, c_s}}: Sigma'_ij += sum c_s A0(m_s^2)/16pi^2 *)
dirReglas = "reglas_v10";
cargaReglas[f0_] := Module[{a = FileNameJoin[{dirReglas, "reglas_f" <> ToString[Round[f0]] <> ".m"}]},
   If[! FileExistsQ[a], Print["ERROR: falta ", a, " (generar con todo_orden/exporta_v10.py)"]; Abort[]];
   Get[a]];

nmS = {"h0", "H0", "A0", "G0", "Hp", "Hm", "Gp", "Gm", "phi0", "phip", "phim", "eta0", "etap", "etam",
       "sig", "Gq0", "Gqp", "Gqm"};
FM = {"t", "b", "Tau", "Tad", "Tb5", "Tb2", "T5", "T6"};
conjS = Association[Thread[nmS -> {"h0", "H0", "A0", "G0", "Hm", "Hp", "Gm", "Gp", "phi0", "phim", "phip",
       "eta0", "etam", "etap", "sig", "Gq0", "Gqm", "Gqp"}]];
posS = Association[Thread[nmS -> Range[18]]];
Nc = 3;

(* ------------------------------------------------------------------------------------ *)
(* 1. Topologias genericas (FeynCalc).  Medida: Int d^Dk/(2pi)^D = I/(16 pi^2) * PaVe.    *)
(* ------------------------------------------------------------------------------------ *)
$KeepLogDivergentScalelessIntegrals = True;
SetOptions[DiracSimplify, DiracSubstitute67 -> False];
(* cinematica en D y en 4 dimensiones *)
SPD[p1, p1] = mb^2; SPD[p2, p2] = mb^2; SPD[p1, p2] = (mh^2 - 2 mb^2)/2;
SP[p1, p1] = mb^2; SP[p2, p2] = mb^2; SP[p1, p2] = (mh^2 - 2 mb^2)/2;

(* proyecta  ubar(p1) X v(p2)  ->  {coef PL, coef PR}  (X ya contiene el i de la amplitud: iM = X) *)
(* v6: proyeccion por trazas (independiente de como FeynCalc escriba las cadenas de espinores).
   ubar(p1) G v(p2) = ubar (FL PL + FR PR) v  <=>  tL = Tr[(p1s+mb) G (p2s-mb) PL] = -2mb^2 FL + 2 p1.p2 FR,
                                                  tR = Tr[(p1s+mb) G (p2s-mb) PR] =  2 p1.p2 FL - 2mb^2 FR *)
proyecta[x_] := Module[{tL, tR, s12 = SP[p1, p2], FL, FR},
  tL = DiracTrace[(GS[p1] + mb) . x . (GS[p2] - mb) . GA[7], DiracTraceEvaluate -> True];
  tR = DiracTrace[(GS[p1] + mb) . x . (GS[p2] - mb) . GA[6], DiracTraceEvaluate -> True];
  (* inversa explicita: det = 4 mb^4 - 4 (p1.p2)^2 *)
  FL = (-2 mb^2 tL - 2 s12 tR)/(4 mb^4 - 4 s12^2);
  FR = (-2 s12 tL - 2 mb^2 tR)/(4 mb^4 - 4 s12^2);
  Expand[{FL, FR}/I]];
proyectaViejo[x_] := Module[{e, r},
  e = DiracSimplify[SpinorUBar[p1, mb] . x . SpinorV[p2, mb]];
  e = DiracSimplify[e /. {DiracGamma[6] -> (1 + DiracGamma[5])/2, DiracGamma[7] -> (1 - DiracGamma[5])/2}];
  e = Expand[e] /. {Spinor[a__] . DiracGamma[5] . Spinor[b__] :> (xPR - xPL),
                     Spinor[a__] . Spinor[b__] :> (xPR + xPL)};
  (* iM = ubar i (FL PL + FR PR) v  ->  F = X/i *)
  {Coefficient[e, xPL], Coefficient[e, xPR]}/I];
(* integral en D dimensiones; el resultado se pasa a 4 dimensiones en la parte de Dirac/momentos,
   conservando el simbolo D de los coeficientes (D -> 4 - 2 eps se aplica en ev[], ver abajo) *)
lazo[x_] := ChangeDimension[Expand[I/(16 Pi^2) PaVeReduce[ToPaVe[TID[x, k], k]]/(I Pi^2)], 4];   (* ToPaVe da I Pi^2 PaVe *)
V[l_, r_] := I (l GA[7] + r GA[6]);   (* GA[7] = PL, GA[6] = PR  (GA7/GA6 NO existen en FeynCalc) *)
SF[q_, m_] := I (GSD[q] + m) FAD[{q, m}];
SS[q_, m_] := I FAD[{q, m}];

archGen = "topologias_genericas_v6.mx";
(* prueba: el arbol debe dar {l, r} *)
Print["prueba proyecta[V[lP,rP]] = ", Simplify[proyecta[V[lP, rP]]], "  (debe ser {lP, rP})"];
If[Simplify[proyecta[V[lP, rP]] - {lP, rP}] =!= {0, 0}, Print["ERROR en proyecta"]; Abort[]];
If[FileExistsQ[archGen],
  Get[archGen]; Print["topologias genericas leidas de ", archGen],
Print["T1 ..."];
(* escalar S con momento k de V1 a V2;  F1: k + p1, F2: k - p2 *)
T1gen = proyecta[lazo[V[aL, aR] . SF[k + p1, m1] . V[hL, hR] . SF[k - p2, m2] . V[cL, cR] SS[k, mS]]];
Print["T2 ..."];
(* fermion X con momento k (de V2 a V1);  S1: p1 - k (sale de V1),  S2: -(p2 + k)...
   vertice SSS: i [c0 + ah ph^2 + a1 q1^2 + a2 q2^2]  con momentos entrantes al vertice SSS *)
T2gen = proyecta[lazo[V[aL, aR] . SF[k, mX] . V[cL, cR] SS[k - p1, mS1] SS[k + p2, mS2] *
   I (c0 + ah SPD[p1 + p2] + a1 SPD[k - p1] + a2 SPD[k + p2])]];
Print["T3 ..."];
(* (a) W(h0 S; b X) en la pata del b, V2(Sbar; X b) en la del bbar: X lleva -k-p2, S lleva k (de V2 a W) *)
T3aGen = proyecta[lazo[V[wL, wR] . SF[-k - p2, mX] . V[cL, cR] SS[k, mS]]];
(* (b) V1(S; b X), W(h0 Sbar; X b): X lleva k + p1 ... *)
T3bGen = proyecta[lazo[V[aL, aR] . SF[k + p1, mX] . V[wL, wR] SS[k, mS]]];
Print["T4, T5 ..."];
T4gen = proyecta[lazo[V[wL, wR] SS[k, mS1] SS[k + p1 + p2, mS2] I (c0 + ah SPD[p1 + p2] + a1 SPD[k] + a2 SPD[k + p1 + p2])]];
T5gen = proyecta[lazo[V[wL, wR] SS[k, mS]]];

Print["autoenergias ..."];
(* b: Sigma(p) = pslash PL SL + pslash PR SR + mb (PL SSL + PR SSR);  convencion de Denner: amputada = +i Sigma *)
sigB = Module[{x},
   x = DiracSimplify[lazo[V[aL, aR] . SF[k + p, mX] . V[cL, cR] SS[k, mS]]];
   x = Expand[-I x /. {DiracGamma[6] -> (1 + DiracGamma[5])/2, DiracGamma[7] -> (1 - DiracGamma[5])/2}]];
(* extraer coeficientes sustituyendo pslash -> xp, gamma5 -> xg *)
sigBc = Module[{e = sigB /. {DiracGamma[Momentum[p, ___], ___] -> xp, DiracGamma[5] -> xg, DOT -> Times}},
   e = Expand[e];
   (* pslash (SL PL + SR PR) = pslash [(SL+SR)/2 + (SR-SL)/2 g5]  ->  SL = c(xp) - c(xp xg)  (v6: sin /2) *)
   {SL -> (Coefficient[e, xp] - Coefficient[e, xp xg]) /. xg -> 0,
    SR -> (Coefficient[e, xp] + Coefficient[e, xp xg]) /. xg -> 0,
    SSL -> ((e /. xp -> 0 /. xg -> 0) - Coefficient[e /. xp -> 0, xg])/mb,
    SSR -> ((e /. xp -> 0 /. xg -> 0) + Coefficient[e /. xp -> 0, xg])/mb}];
sigBseag = -I lazo[I (wL GA[7] + wR GA[6]) SS[k, mS]];       (* FFSS(b b; S Sbar): solo PL, PR *)
(* h: amputada = +i Sigma_hh(p^2) *)
(* traza evaluada explicitamente; los propagadores escalares fuera de la traza *)
sigHF = Expand[-I (-1) Nc lazo[I^2 FAD[{k, mA}, {k + p, mB}] *
    DiracTrace[V[aL, aR] . (GSD[k] + mA) . V[cL, cR] . (GSD[k + p] + mB), DiracTraceEvaluate -> True]]];
sigHS = Expand[-I lazo[I (ca0 + cah SPD[p] + ca1 SPD[k] + ca2 SPD[k + p]) I (cb0 + cbh SPD[p] + cb1 SPD[k] + cb2 SPD[k + p]) *
       SS[k, mS1] SS[k + p, mS2]]];
  DumpSave[archGen, {T1gen, T2gen, T3aGen, T3bGen, T4gen, T5gen, sigB, sigBc, sigBseag, sigHF, sigHS}];
  Print["topologias genericas guardadas en ", archGen]];
Print["topologias genericas listas"];

(* ------------------------------------------------------------------------------------ *)
(* 2. Funciones escalares numericas:  X = polo*DeltaUV + finito  (mu^2 = mu2)            *)
(* ------------------------------------------------------------------------------------ *)
ie = 10.^-12;
nA0[m2_] := If[m2 == 0, 0, m2 (DeltaUV + 1 - Log[m2/mu2])];
(* mu2 queda simbolico fuera de NIntegrate (se sustituye despues en ev[]) *)
nB0[p2_, ma_, mc_] := DeltaUV + Log[mu2] + nB0int[p2, ma, mc];
nB0int[p2_, ma_, mc_] := nB0int[p2, ma, mc] = -NIntegrate[Log[x ma + (1 - x) mc - x (1 - x) p2 - I ie], {x, 0, 1},
    PrecisionGoal -> 10, Method -> "GaussKronrodRule"];
nDB0[p2_, ma_, mc_] := nDB0[p2, ma, mc] = NIntegrate[x (1 - x)/(x ma + (1 - x) mc - x (1 - x) p2 - I ie), {x, 0, 1},
    PrecisionGoal -> 8];
(* C0 (convencion LoopTools/FeynCalc): denominadores q^2-m1, (q+r1)^2-m2, (q+r2)^2-m3,
   r1^2 = s1, (r2-r1)^2 = s2, r2^2 = s3 *)
(* v8.2: C0 semianalitico.  La integral en y se hace en forma cerrada (logaritmos) y el limite i0 -> 0+ se toma
   exacto: Q(y) - i0 = a (y - y1')(y - y2'), con y_k' = y_k + i0 sgn(1/Q'(y_k)) para raices reales.
   La version anterior (NIntegrate 2D con ie = 10^-12) daba ruido de +-0.006 en T2 por el corte h -> G G. *)
nC0Lg[u_, s_] := Log[Abs[u]] + If[u < 0, I Pi s, 0];          (* log(u + i0 s), u real *)
nC0in[x_?NumericQ, S1_, S2_, S3_, M1_, M2_, M3_] := Module[{r12 = (S1 + S3 - S2)/2, a, b, c, Y, dd, d, y1, y2, g1, g2},
   a = S3; b = M3 - M1 - S3 + 2 x r12; c = x M2 + (1 - x) M1 - x S1 + x^2 S1; Y = 1 - x;
   Which[
     Abs[a] < 10^-12 && Abs[b] < 10^-12, Y/c,
     Abs[a] < 10^-12, (nC0Lg[b Y + c, -1] - nC0Lg[c, -1])/b,
     True,
       dd = b^2 - 4 a c;
       If[dd < 0,
         d = I Sqrt[-dd]; y1 = (-b + d)/(2 a); y2 = (-b - d)/(2 a);
         (Log[Y - y1] - Log[-y1] - Log[Y - y2] + Log[-y2])/(a (y1 - y2)),
         d = Sqrt[dd]; y1 = (-b + d)/(2 a); y2 = (-b - d)/(2 a);
         g1 = Sign[2 a y1 + b]; g2 = Sign[2 a y2 + b];
         (nC0Lg[Y - y1, -g1] - nC0Lg[-y1, -g1] - nC0Lg[Y - y2, -g2] + nC0Lg[-y2, -g2])/(a (y1 - y2))]]];
nC0[s1_, s2_, s3_, m1_, m2_, m3_] := nC0[s1, s2, s3, m1, m2, m3] = Module[{w = SetPrecision[{s1, s2, s3, m1, m2, m3}, 25]},
   N[-NIntegrate[nC0in[x, Sequence @@ w], {x, 0, 1}, WorkingPrecision -> 25, PrecisionGoal -> 9,
      MaxRecursion -> 40, AccuracyGoal -> 20]]];
(* autoprueba contra Python/mpmath (limite i0 -> 0 exacto) *)
Print["prueba C0 sin corte  = ", nC0[17.4724, 15650.01, 17.4724, 10.^6, 17.4724, 10.^6], "   (debe ser -1.00376939076*10^-6)"];
Print["prueba C0 con corte  = ", nC0[17.4724, 15650.01, 17.4724, 10.^-6, 17.4724, 10.^-6], "   (debe ser 0.00460978863 - 0.00136715794 I)"];
Print["prueba C0 S pesado   = ", nC0[17.4724, 15650.01, 17.4724, 250000., 17.4724, 10.^-6], "   (debe ser -1.47260868e-5 - 1.21760633e-5 I)"];
numPaVe = {PaVe[0, {}, {m_}] :> nA0[m], PaVe[0, {a_}, {b_, c_}] :> nB0[a, b, c],
           PaVe[0, {a_, b_, c_}, {d_, e_, g_}] :> nC0[a, b, c, d, e, g],
           A0[m_] :> nA0[m], B0[a_, b_, c_] :> nB0[a, b, c], C0[a_, b_, c_, d_, e_, g_] :> nC0[a, b, c, d, e, g],
           DB0[a_, b_, c_] :> nDB0[a, b, c]};
(* derivada respecto de p^2 de un resultado de autoenergia: D[B0[p^2,...], p^2] -> DB0 *)
derivP2[e_] := Module[{z = e /. Pair[Momentum[p, ___], Momentum[p, ___]] -> pp},
   D[z /. {B0[pp, a_, b_] :> B0f[pp, a, b], PaVe[0, {pp}, {a_, b_}] :> B0f[pp, a, b]}, pp] /. Derivative[1, 0, 0][B0f][pp, a_, b_] :> DB0[pp, a, b] /.
     B0f -> B0];

(* ------------------------------------------------------------------------------------ *)
(* 3. Acoplamientos numericos                                                           *)
(* ------------------------------------------------------------------------------------ *)
(* masas del punto calibrado; Goldstones (masa 0) -> regulador IR lamIR *)
goldstones = {"G0", "Gp", "Gm", "Gq0", "Gqp", "Gqm"};
parNum[f0_, lamIR_] := Module[{m2 = m2N},
  Do[m2[g] = lamIR, {g, goldstones}];
  <|"rep" -> {}, "m2S" -> m2|>];

ordena[K_List] := SortBy[K, posS];
yuk[K_List, fb_, ff_, rep_] := yukN[ordena[K], fb, ff];
(* SSS:  regla/I = c0 + sum_x alpha_x k_x^2  (momentos entrantes);  legs = {h0, X, Y} *)
sss[legs_List, rep_] := Module[{key = ordena[legs], c0, alk, al = {0, 0, 0}, usado = {False, False, False}},
  {c0, alk} = sssN[key];
  Do[Do[If[! usado[[pp]] && key[[pp]] == legs[[n]], usado[[pp]] = True; al[[n]] = alk[[pp]]; Break[]], {pp, 3}], {n, 3}];
  {c0, al}];

(* ------------------------------------------------------------------------------------ *)
(* 4. Suma sobre reglas                                                                 *)
(* ------------------------------------------------------------------------------------ *)
calcula[f0_, lamIR_: lamIRIn, mu2v_: mhIn^2] := Module[{P = (cargaReglas[f0]; parNum[f0, lamIR]), rep, m2S, mFn, mbv, mhv, kin,
    T = <|"T1" -> {0, 0}, "T2" -> {0, 0}, "T3" -> {0, 0}, "T4" -> {0, 0}, "T5" -> {0, 0}|>, add, z, w, a, c, hh,
    sL = 0, sR = 0, sSL = 0, sSR = 0, dsL = 0, dsR = 0, dsSL = 0, dsSR = 0, dSigH = 0, ev, dmb, dZL, dZR, dZh, g, ct, tot, tim, dSigQ, dZhQ, dZHh, gH, dSigGG, dvv, totGF, dbeta, dlg, totOS, dZSh, gS, sigPar, totA, totB, totOSA, totOSB},
  rep = P["rep"]; m2S = P["m2S"];
  mFn = mFN;
  mbv = mFn["b"]; mhv = Sqrt[m2N["h0"]];
  kin = {mb -> mbv, mh -> mhv};
  (* D -> 4 - 2 eps, DeltaUV -> 1/eps (MS-bar): los terminos (D-4) x polo dan las partes racionales *)
  ev[e_List] := ev /@ e;
  ev[e_] := Module[{x = e /. kin /. numPaVe /. mu2 -> mu2v /. D -> 4 - 2 eps /. DeltaUV -> 1/eps},
     If[! FreeQ[x, PaVe | A0 | B0 | C0 | DB0 | GA6 | GA7 | mh2 | mH02 | aL | aR | cL | cR | wL | wR],
        Print["  AVISO ev: quedan simbolos sin evaluar: ",
          Union[Cases[x, PaVe[__] | GA6 | GA7 | mh2 | mH02 | aL | aR | cL | cR | wL | wR, Infinity]][[;; UpTo[5]]]]; Abort[]];
     x = Expand[Normal[Series[x, {eps, 0, 0}]]];
     Coefficient[x, eps, -1] DeltaUV + Coefficient[x, eps, 0]];
  add[t_, x_] := (T[t] += x);
  tim = AbsoluteTime[];
  (* T1 *)
  Do[a = yuk[{s}, "b", F1, rep]; If[a == {0, 0}, Continue[]];
     Do[hh = yuk[{"h0"}, F1, F2, rep]; c = yuk[{conjS[s]}, F2, "b", rep];
        If[hh == {0, 0} || c == {0, 0}, Continue[]];
        add["T1", ev[T1gen /. {aL -> a[[1]], aR -> a[[2]], hL -> hh[[1]], hR -> hh[[2]], cL -> c[[1]], cR -> c[[2]],
             m1 -> mFn[F1], m2 -> mFn[F2], mS -> Sqrt[m2S[s]]}]], {F2, FM}], {s, nmS}, {F1, FM}];
  Print["  T1 listo (", Round[AbsoluteTime[] - tim], " s)"];
  (* T2 *)
  Do[{z, w} = sss[{"h0", conjS[s1], conjS[s2]}, rep];
     If[z == 0 && w == {0, 0, 0}, Continue[]];
     Do[a = yuk[{s1}, "b", X, rep]; c = yuk[{s2}, X, "b", rep];
        If[a == {0, 0} || c == {0, 0}, Continue[]];
        (* momentos entrantes al SSS: h0 (p1+p2), S1bar: (p1-k)... con signos irrelevantes para q^2 *)
        add["T2", ev[T2gen /. {aL -> a[[1]], aR -> a[[2]], cL -> c[[1]], cR -> c[[2]], c0 -> z, ah -> w[[1]],
             a1 -> w[[2]], a2 -> w[[3]], mX -> mFn[X], mS1 -> Sqrt[m2S[s1]], mS2 -> Sqrt[m2S[s2]]}]], {X, FM}],
     {s1, nmS}, {s2, nmS}];
  Print["  T2 listo (", Round[AbsoluteTime[] - tim], " s)"];
  (* T3 *)
  Do[w = yuk[{"h0", s}, "b", X, rep]; c = yuk[{conjS[s]}, X, "b", rep];
     If[w != {0, 0} && c != {0, 0}, add["T3", ev[T3aGen /. {wL -> w[[1]], wR -> w[[2]], cL -> c[[1]], cR -> c[[2]],
        mX -> mFn[X], mS -> Sqrt[m2S[s]]}]]];
     a = yuk[{s}, "b", X, rep]; w = yuk[{"h0", conjS[s]}, X, "b", rep];
     If[a != {0, 0} && w != {0, 0}, add["T3", ev[T3bGen /. {aL -> a[[1]], aR -> a[[2]], wL -> w[[1]], wR -> w[[2]],
        mX -> mFn[X], mS -> Sqrt[m2S[s]]}]]], {s, nmS}, {X, FM}];
  (* T4 *)
  Do[If[posS[s2] < posS[s1], Continue[]];
     w = yuk[{s1, s2}, "b", "b", rep]; If[w == {0, 0}, Continue[]];
     {z, c} = sss[{"h0", conjS[s1], conjS[s2]}, rep];
     add["T4", If[s1 === s2, 1/2, 1] ev[T4gen /. {wL -> w[[1]], wR -> w[[2]], c0 -> z, ah -> c[[1]], a1 -> c[[2]],
        a2 -> c[[3]], mS1 -> Sqrt[m2S[s1]], mS2 -> Sqrt[m2S[s2]]}]], {s1, nmS}, {s2, nmS}];
  (* T5 *)
  Do[If[posS[conjS[s]] < posS[s], Continue[]];
     w = yuk[{"h0", s, conjS[s]}, "b", "b", rep]; If[w == {0, 0}, Continue[]];
     add["T5", If[conjS[s] === s, 1/2, 1] ev[T5gen /. {wL -> w[[1]], wR -> w[[2]], mS -> Sqrt[m2S[s]]}]], {s, nmS}];
  Print["  vertice listo (", Round[AbsoluteTime[] - tim], " s)"];
  (* autoenergia del b en p^2 = mb^2 y su derivada *)
  Module[{cs, dcs, sub},
    cs = sigBc; dcs = {SL -> derivP2[SL /. sigBc], SR -> derivP2[SR /. sigBc], SSL -> derivP2[SSL /. sigBc], SSR -> derivP2[SSR /. sigBc]};
    Do[a = yuk[{s}, "b", X, rep]; c = yuk[{conjS[s]}, X, "b", rep];
       If[a == {0, 0} || c == {0, 0}, Continue[]];
       sub = {aL -> a[[1]], aR -> a[[2]], cL -> c[[1]], cR -> c[[2]], mX -> mFn[X], mS -> Sqrt[m2S[s]],
              Pair[Momentum[p, ___], Momentum[p, ___]] -> mbv^2, pp -> mbv^2};
       sL += ev[SL /. cs /. sub]; sR += ev[SR /. cs /. sub]; sSL += ev[SSL /. cs /. sub]; sSR += ev[SSR /. cs /. sub];
       dsL += ev[SL /. dcs /. sub]; dsR += ev[SR /. dcs /. sub]; dsSL += ev[SSL /. dcs /. sub]; dsSR += ev[SSR /. dcs /. sub],
       {s, nmS}, {X, FM}];
    Do[If[posS[conjS[s]] < posS[s], Continue[]];
       w = yuk[{s, conjS[s]}, "b", "b", rep]; If[w == {0, 0}, Continue[]];
       z = If[conjS[s] === s, 1/2, 1] ev[proyectaSeag[sigBseag] /. {wL -> w[[1]], wR -> w[[2]], mS -> Sqrt[m2S[s]]}];
       sSL += z[[1]]/mbv; sSR += z[[2]]/mbv, {s, nmS}]];
  (* Denner (3.20):  dm/m = Re(SL+SR+SSL+SSR)/2;  dZ^{L,R} = -Re S^{L,R} - mb^2 Re(S'L+S'R+S'SL+S'SR) *)
  dmb = (sL + sR + sSL + sSR)/2;
  dZL = -sL - mbv^2 (dsL + dsR + dsSL + dsSR);
  dZR = -sR - mbv^2 (dsL + dsR + dsSL + dsSR);
  (* dZh: fermiones *)
  Module[{dF = derivP2[sigHF], dS = derivP2[sigHS], z1, z2},
    Do[z1 = yuk[{"h0"}, A, B, rep]; z2 = yuk[{"h0"}, B, A, rep];
       If[z1 == {0, 0} || z2 == {0, 0}, Continue[]];
       dSigH += ev[dF /. {aL -> z1[[1]], aR -> z1[[2]], cL -> z2[[1]], cR -> z2[[2]], mA -> mFn[A], mB -> mFn[B],
           pp -> mhv^2}], {A, FM}, {B, FM}];
    Do[If[posS[s2] < posS[s1], Continue[]];
       z1 = sss[{"h0", s1, s2}, rep]; z2 = sss[{"h0", conjS[s1], conjS[s2]}, rep];
       If[(z1[[1]] == 0 && z1[[2]] == {0, 0, 0}) || (z2[[1]] == 0 && z2[[2]] == {0, 0, 0}), Continue[]];
       dSigH += If[s1 === s2, 1/2, 1] ev[dS /. {ca0 -> z1[[1]], cah -> z1[[2, 1]], ca1 -> z1[[2, 2]], ca2 -> z1[[2, 3]],
           cb0 -> z2[[1]], cbh -> z2[[2, 1]], cb1 -> z2[[2, 2]], cb2 -> z2[[2, 3]],
           mS1 -> Sqrt[m2S[s1]], mS2 -> Sqrt[m2S[s2]], pp -> mhv^2}], {s1, nmS}, {s2, nmS}]];
  (* seagulls cuarticos derivativos h0 h0 S Sbar (de cuarticos_R4.py): Sigma'_hh += sum_s c_s A0(m_s^2) *)
  dSigQ = ev[1/(16 Pi^2) Total[#[[2]] nA0[m2S[#[[1]]]] & /@ cuartN[{"h0", "h0"}]]];
  dZhQ = -dSigQ;
  dZh = -dSigH - dSigQ;
  (* mezcla H0-h0, esquema simetrico (el de polos_neutros.py; la parte antisimetrica va a delta alpha):
     dZ_Hh = -[Re Sigma_Hh(mH^2) - Re Sigma_Hh(mh^2)]/(mH^2 - mh^2)  (sin tadpoles ni contraterminos de masa,
     que no dependen de p^2 y se cancelan en la diferencia).  Termino en el vertice: 1/2 dZ_Hh g_H. *)
  Module[{sF = 0, sS = 0, at, z1, z2, mH2 = m2S["H0"], mh2v = mhv^2, reP, sigHh},
    at[e_, q2_] := e /. {Pair[Momentum[p, ___], Momentum[p, ___]] -> q2, pp -> q2};
    reP[z_] := Re[Coefficient[Expand[z], DeltaUV]] DeltaUV + Re[Expand[z] /. DeltaUV -> 0];
    sigHh[q2_] := Module[{t = 0},
      Do[z1 = yuk[{"H0"}, A, B, rep]; z2 = yuk[{"h0"}, B, A, rep];
         If[z1 == {0, 0} || z2 == {0, 0}, Continue[]];
         t += ev[at[sigHF, q2] /. {aL -> z1[[1]], aR -> z1[[2]], cL -> z2[[1]], cR -> z2[[2]], mA -> mFn[A], mB -> mFn[B]}],
         {A, FM}, {B, FM}];
      Do[If[posS[s2] < posS[s1], Continue[]];
         z1 = sss[{"H0", s1, s2}, rep]; z2 = sss[{"h0", conjS[s1], conjS[s2]}, rep];
         If[(z1[[1]] == 0 && z1[[2]] == {0, 0, 0}) || (z2[[1]] == 0 && z2[[2]] == {0, 0, 0}), Continue[]];
         t += If[s1 === s2, 1/2, 1] ev[at[sigHS, q2] /. {ca0 -> z1[[1]], cah -> z1[[2, 1]], ca1 -> z1[[2, 2]], ca2 -> z1[[2, 3]],
             cb0 -> z2[[1]], cbh -> z2[[2, 1]], cb1 -> z2[[2, 2]], cb2 -> z2[[2, 3]],
             mS1 -> Sqrt[m2S[s1]], mS2 -> Sqrt[m2S[s2]]}], {s1, nmS}, {s2, nmS}];
      t];
    dZHh = -reP[(sigHh[mH2] - sigHh[mh2v])/(mH2 - mh2v)]
           - reP[ev[1/(16 Pi^2) Total[#[[2]] nA0[m2S[#[[1]]]] & /@ cuartN[{"H0", "h0"}]]]];
    (* v10: mezcla sigma-h (a todo orden sigma y h se mezclan a O(v/f)): mismo esquema simetrico que H-h *)
    sigPar[sA_, q2_] := Module[{t = 0},
      Do[z1 = yuk[{sA}, A, B, rep]; z2 = yuk[{"h0"}, B, A, rep];
         If[z1 == {0, 0} || z2 == {0, 0}, Continue[]];
         t += ev[at[sigHF, q2] /. {aL -> z1[[1]], aR -> z1[[2]], cL -> z2[[1]], cR -> z2[[2]], mA -> mFn[A], mB -> mFn[B]}],
         {A, FM}, {B, FM}];
      Do[If[posS[s2] < posS[s1], Continue[]];
         z1 = sss[{sA, s1, s2}, rep]; z2 = sss[{"h0", conjS[s1], conjS[s2]}, rep];
         If[(z1[[1]] == 0 && z1[[2]] == {0, 0, 0}) || (z2[[1]] == 0 && z2[[2]] == {0, 0, 0}), Continue[]];
         t += If[s1 === s2, 1/2, 1] ev[at[sigHS, q2] /. {ca0 -> z1[[1]], cah -> z1[[2, 1]], ca1 -> z1[[2, 2]], ca2 -> z1[[2, 3]],
             cb0 -> z2[[1]], cbh -> z2[[2, 1]], cb1 -> z2[[2, 2]], cb2 -> z2[[2, 3]],
             mS1 -> Sqrt[m2S[s1]], mS2 -> Sqrt[m2S[s2]]}], {s1, nmS}, {s2, nmS}];
      t];
    dZSh = -reP[(sigPar["sig", m2S["sig"]] - sigPar["sig", mh2v])/(m2S["sig"] - mh2v)]
           - reP[ev[1/(16 Pi^2) Total[#[[2]] nA0[m2S[#[[1]]]] & /@ cuartN[{"sig", "h0"}]]]];
    (* v8: esquema G_F (limite gaugeless): Sigma_WW(0)/MW^2 <-> Sigma'_{G+G-}(0) del Goldstone cargado comido.
       dv/v = 1/2 dZ_{G+} = -1/2 Re Sigma'_{G+G-}(0);  derivada por diferencia central con dq2 = 10 GeV^2. *)
    Module[{sGG, dq2 = 10.},
      sGG[q2_] := Module[{t = 0},
        Do[z1 = yuk[{"Gp"}, A, B, rep]; z2 = yuk[{"Gm"}, B, A, rep];
           If[z1 == {0, 0} || z2 == {0, 0}, Continue[]];
           t += ev[at[sigHF, q2] /. {aL -> z1[[1]], aR -> z1[[2]], cL -> z2[[1]], cR -> z2[[2]], mA -> mFn[A], mB -> mFn[B]}],
           {A, FM}, {B, FM}];
        Do[If[posS[s2] < posS[s1], Continue[]];
           z1 = sss[{"Gp", s1, s2}, rep]; z2 = sss[{"Gm", conjS[s1], conjS[s2]}, rep];
           If[(z1[[1]] == 0 && z1[[2]] == {0, 0, 0}) || (z2[[1]] == 0 && z2[[2]] == {0, 0, 0}), Continue[]];
           t += If[s1 === s2, 1/2, 1] ev[at[sigHS, q2] /. {ca0 -> z1[[1]], cah -> z1[[2, 1]], ca1 -> z1[[2, 2]], ca2 -> z1[[2, 3]],
               cb0 -> z2[[1]], cbh -> z2[[2, 1]], cb1 -> z2[[2, 2]], cb2 -> z2[[2, 3]],
               mS1 -> Sqrt[m2S[s1]], mS2 -> Sqrt[m2S[s2]]}], {s1, nmS}, {s2, nmS}];
        t];
      dSigGG = reP[(sGG[dq2] - sGG[-dq2])/(2 dq2)]
               + reP[ev[1/(16 Pi^2) Total[#[[2]] nA0[m2S[#[[1]]]] & /@ cuartN[{"Gp", "Gm"}]]]];
      dvv = -dSigGG/2];
    (* v9: beta on-shell por la mezcla A0-G0 (gaugeless).  Condiciones Sigma^_GA(0) = Sigma^_GA(mA^2) = 0 con
       renormalizacion de campo general en la base de masa; la parte antisimetrica es la rotacion d beta:
         dbeta = J [Sigma_GA(0) - Sigma_GA(mA^2)]/(2 mA^2),  J = (R' R^T)_GA = -1
       (h12 = sb G0 - cb A0, h22 = cb G0 + sb A0: zphi.py, masas_escalares.py).  Los tadpoles no dependen de p^2
       y se cancelan en la diferencia.  Sigma_GA(0) se toma como promedio en q2 = +-dq2 (evita q2 = 0 exacto). *)
    Module[{sAG, mA2v = m2S["A0"], dq2 = 10.},
      sAG[q2_] := Module[{t = 0},
        Do[z1 = yuk[{"A0"}, A, B, rep]; z2 = yuk[{"G0"}, B, A, rep];
           If[z1 == {0, 0} || z2 == {0, 0}, Continue[]];
           t += ev[at[sigHF, q2] /. {aL -> z1[[1]], aR -> z1[[2]], cL -> z2[[1]], cR -> z2[[2]], mA -> mFn[A], mB -> mFn[B]}],
           {A, FM}, {B, FM}];
        Do[If[posS[s2] < posS[s1], Continue[]];
           z1 = sss[{"A0", s1, s2}, rep]; z2 = sss[{"G0", conjS[s1], conjS[s2]}, rep];
           If[(z1[[1]] == 0 && z1[[2]] == {0, 0, 0}) || (z2[[1]] == 0 && z2[[2]] == {0, 0, 0}), Continue[]];
           t += If[s1 === s2, 1/2, 1] ev[at[sigHS, q2] /. {ca0 -> z1[[1]], cah -> z1[[2, 1]], ca1 -> z1[[2, 2]], ca2 -> z1[[2, 3]],
               cb0 -> z2[[1]], cbh -> z2[[2, 1]], cb1 -> z2[[2, 2]], cb2 -> z2[[2, 3]],
               mS1 -> Sqrt[m2S[s1]], mS2 -> Sqrt[m2S[s2]]}], {s1, nmS}, {s2, nmS}];
        (* seagull cuartico derivativo: Sigma_AG(p^2) contiene p^2 sum_s c_s A0(m_s^2)/16pi^2 *)
        t + q2 ev[1/(16 Pi^2) Total[#[[2]] nA0[m2S[#[[1]]]] & /@ cuartN[{"A0", "G0"}]]]];
      dbeta = -reP[((sAG[dq2] + sAG[-dq2])/2 - sAG[mA2v])/(2 mA2v)]]];
  g = yuk[{"h0"}, "b", "b", rep];
  gH = yuk[{"H0"}, "b", "b", rep]; gS = yuk[{"sig"}, "b", "b", rep];
  ct = dmb + dZh/2 + (dZL + dZR)/2;
  tot = Total[Values[T]] + g ct + gH dZHh/2 + gS dZSh/2;
  (* v10: delta g/g contiene c dv/v con c = dln(g/mb)/dln vW (+ c_f en el esquema A); v9: c = -1 *)
  totA = tot + g (coefN["cv"] + coefN["cf"]) dvv;
  totB = tot + g coefN["cv"] dvv;
  totGF = totA;
  (* v9: d ln(g_hbb/mb)/d beta a nivel arbol (yb y demas parametros fijos; ~ -cot beta + O(v^2/f^2)) *)
  dlg = coefN["cb"];          (* v10: dln(g/mb)/dbeta a vW y angulos CP-par fijos, del motor (polo_todo.py) *)
  totOS = totGF + g dlg dbeta; totOSA = totOS; totOSB = totB + g dlg dbeta;
  <|"f" -> f0, "g" -> g, "T" -> T, "dmb" -> dmb, "dZL" -> dZL, "dZR" -> dZR, "dZh" -> dZh, "tot" -> tot,
    "dvv" -> dvv, "totGF" -> totGF, "dbeta" -> dbeta, "dlg" -> dlg, "totOS" -> totOS,
    "polo/arbol OS" -> Coefficient[Expand[totOS/g[[1]]], DeltaUV] 16 Pi^2,
    "polo/arbol OS B" -> Coefficient[Expand[totOSB/g[[1]]], DeltaUV] 16 Pi^2,
    "finito/arbol OS B" -> (Expand[totOSB/g] /. DeltaUV -> 0),
    "dZSh" -> dZSh, "gS" -> gS, "mixS/arbol" -> gS[[1]] dZSh/2/g[[1]], "polosPy" -> polosPy, "coef" -> coefN,
    "finito/arbol OS" -> (Expand[totOS/g] /. DeltaUV -> 0),
    "polo/arbol GF" -> Coefficient[Expand[totGF/g[[1]]], DeltaUV] 16 Pi^2,
    "finito/arbol GF" -> (Expand[totGF/g] /. DeltaUV -> 0),
    "dZhQ" -> dZhQ, "dZHh" -> dZHh, "gH" -> gH, "mix/arbol" -> gH[[1]] dZHh/2/g[[1]],
    "polo/arbol" -> Coefficient[Expand[tot/g[[1]]], DeltaUV] 16 Pi^2,
    "dkappa_b(MSbar)" -> -Coefficient[Expand[tot[[1]]/g[[1]]], DeltaUV] DeltaUV,
    "finito/arbol" -> (Expand[tot/g] /. DeltaUV -> 0)|>];
proyectaSeag[e_] := Module[{x = Expand[e /. {DiracGamma[6] -> xPR, DiracGamma[7] -> xPL}]},
   {Coefficient[x, xPL], Coefficient[x, xPR]}];

(* ------------------------------------------------------------------------------------ *)
(* 5. Ejecucion                                                                          *)
(* ------------------------------------------------------------------------------------ *)
pl[z_] := Chop[16 Pi^2 Re[Coefficient[Expand[z], DeltaUV]], 10^-9];
fi[z_] := Chop[Re[Expand[z] /. DeltaUV -> 0], 10^-12];
res = {};
Do[
  r = TimeConstrained[calcula[f0], 7200, $Failed];
  If[r === $Failed, Print["f = ", f0, ": tiempo agotado"]; Continue[]];
  AppendTo[res, r];
  With[{pGF = Chop[r["polo/arbol GF"][[1]]], pOS = Chop[r["polo/arbol OS"][[1]]], fGF = Re[r["finito/arbol GF"][[1]]],
        fOS = Re[r["finito/arbol OS"][[1]]], L = Log[f0^2/mhIn^2]},
    Print["f = ", f0, "   polo G_F(A) ", pGF, "  ->  polo OS esquema A ", pOS, "   [Python: ", r["polosPy"]["PA"], "]   (PL-PR OS: ", Chop[r["polo/arbol OS"][[1]] - r["polo/arbol OS"][[2]], 10^-8], ")"];
    Print["   esquema B (f MS-bar): polo ", Chop[r["polo/arbol OS B"][[1]]], " [Python: ", r["polosPy"]["PB"], "]   finito mu = mh ", 100 Re[r["finito/arbol OS B"][[1]]], " %",
          "    mezcla sigma-h: polo ", pl[r["mixS/arbol"]], " [Python: ", r["polosPy"]["zSig"], "]  finito ", fi[r["mixS/arbol"]]];
    Print["   dbeta: polo ", pl[r["dbeta"]], "  finito ", fi[r["dbeta"]], "   dln(g/mb)/dbeta = ", r["dlg"], "  (-cot b = ", -Cot[betaIn], ")"];
    Print["   finito OS:  mu = mh ", 100 fOS, " %    mu = f ", 100 (fOS + pOS/(16 Pi^2) L), " %",
          "      [G_F MSbar(beta): mu = mh ", 100 fGF, " %   mu = f ", 100 (fGF + pGF/(16 Pi^2) L), " %]"]],
  {f0, {1435., 1475., 1500., 1550., 1590., 1600., 1610., 1650., 1700., 1750., 1800., 1900., 2000., 2500., 3000.,
        5000., 10000., 30000., 100000.}}];
Print["\nTABLA v10 (f, polo GF(A), Re fin GF(A), polo OS A, Re fin OS A, polo dbeta, fin dbeta, dlg, polo OS B, Re fin OS B)  [finitos en mu = mh]:"];
Do[Print["  {", x["f"], ", ",
   StringRiffle[ToString[N[#], InputForm] & /@ {Chop[x["polo/arbol GF"][[1]]], Re[x["finito/arbol GF"][[1]]],
      Chop[x["polo/arbol OS"][[1]]], Re[x["finito/arbol OS"][[1]]], pl[x["dbeta"]], fi[x["dbeta"]], x["dlg"],
      Chop[x["polo/arbol OS B"][[1]]], Re[x["finito/arbol OS B"][[1]]]}, ", "], "},"], {x, res}];
(* estabilidad IR *)
rIR = calcula[1435., lamIRIn/100];
Print["IR: finito/arbol OS con lamIR/100 = ", Chop[rIR["finito/arbol OS"]], "   (lamIR: ", Chop[res[[1]]["finito/arbol OS"]], ")"];
Put[res, "vertices_v10_resultados.m"];
Print["guardado vertices_v10_resultados.m"];
