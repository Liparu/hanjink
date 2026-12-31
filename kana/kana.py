"""Reads one handwritten kana from its pen strokes. One file, no imports, Python 3.9 or newer.

    import kana
    kana.read([[(10, 30), (90, 25)], [(50, 5), (45, 95)], ...])     -> [('ナ', 0.62), ('ヤ', 0.05), ...]
    kana.read(strokes, only=kana.HIRAGANA)                          only hiragana

A stroke is a list of points (x, y), y grows downwards, any unit and place. The order and the direction of the
strokes play no part. ヘ and へ are drawn alike: `only` decides. Small kana (っ, ャ) differ from large ones in
size only, so the answer is always the large one; kana.SMALL turns it into the small one.

    python kana.py < strokes.json        [[[x, y], [x, y], ...], ...], one drawing a line
"""
HIRAGANA = 'あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん'
KATAKANA = ''.join(chr(ord(c) + 96) for c in HIRAGANA) + 'ー'
BASE = HIRAGANA + KATAKANA
VOICED = BASE[5:20] + BASE[25:30] + BASE[51:66] + BASE[71:76]                   # か-と は-ほ カ-ト ハ-ホ
CHARS = ([(c, i, 0) for i, c in enumerate(BASE)] + [(chr(ord(c) + 1), BASE.index(c), 1) for c in VOICED]
         + [('ヴ', 48, 1)] + [(chr(ord(c) + 2), BASE.index(c), 2) for c in BASE[25:30] + BASE[71:76]])
SMALL = dict(zip('あいうえおつやゆよわアイウエオツヤユヨワカケ', 'ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ'))
HIRAGANA, KATAKANA = [''.join(c for c, i, _ in CHARS if (i < 46) == h) for h in (True, False)]

SIDE, PIECES, EDGE = 32, 160, 1.5
LAYERS = (16, 5, 2), (32, 3, 1), (48, 3, 2), (64, 3, 2), (64, 3, 1), (96, 3, 1)                       # planes, window, stride
STEPS = .2077, .01802, .1376, .005973, .1236, .2702, .01186, .2579, .2654, .01274, .07661, .2352, .0433, .2912, .2, .01767, .1952, .03949, .1127, .1175, .1858
WEIGHTS = r"""
T!v5I0oVHivLL5Q~f$ngJ0p=%uXQLM|]\&$X~c7s_h]q?$n,f=;*@o-P_Rk8noy`19~}y0O}:u83Yudp<p<.W}Bk$u23=[kC:Y!Y8-%hy2*.~xNCt&<j=C
xKT@pNA(jJGW7qpjE=S|1+]y&d.Nxqhsi9*c=+8OH*eOj.B;#gCw?aY-3c0z0$^H5qvC0]hgoY4?q*%96fcO{Mi(;B+/|4dO6]}Cp2kC9C9}FUv?Zkko!=t$
E#(b'55_3]oKW:JZ'iR,^[}L^[>\Y=vOA||;`Ec&6%)1::&Qh'5MpI.LI^orKBRtk#t7QF7T+8{gi)aujuvJv1F4j1P&,Vh}!k^i1O,qyfER7>K5BJAOeg
i%(S._SkaLX-X4}1=Hi:VJUHp,8ynsfV0&t3TJMFP>#/X#%^%L?~)PXsIvf+Pf%:90i}sFb@{3r^r2+#XuwA/A}JfG_?UhE82F'w3i:;,pdR6nK{8;wy8+x
Zh_r'Y=S`fL3fv;py&~&BWk}!{HNl)TyORWE5^5ew0zB&^jNNG[!Gnqh\k#4cA~w2ytSkM,5fUtV/k2KqPAY`[%E2SnC;PRrA*!=;gRIW6$I79)F/3sqso
S2{N0zthBXeL1'Q!/nL9Oh'wj58NHgw+xL<bDGX?={&aynCWXiDzg$c~iwY@5@O4$~kMTYUF[}5IJhE9<D&jX9?A_k^h=)Kt8<;Z}t<I9^_UgGg[dLD;+yq
\BM4C3jN,si&<:0<sZl`^2(<X2Ldnh.q'_5oTh:=[A>XcHPRFs[JlpzXC&+M^#jG-vNqiBQ,9{9]TCP,>B{a}l%r}*?b!k)rQcS-xyAC&V0yI~Sh`dn|HSZ
WJlts1Vo.M{i#%{9C,qLc||jMKV3@m!HN.ES;_\-PGXlTiF,G4k)T}jFb!HPU4_L{+cus@3%74}KI}ZFNPkZz(HVt+tVX)Gg93IIt/IB}OVBxXE_[d'q
B[cAu0~#s]Rpfayiph@>)Q{T7-RQXy3Ws_\8f1|nFB%P4H-<Ea=u$,.FLXqT(~R'Rq3bV_J6C\am/u'DD?KFn~,Vn+zi=^'38e([Zn;?L4+>#>023L_56
wfB^NAZ5CEc?ikcD%N6bY16*KZ6r>h8U-65([r{'q.!<'vZosTvl#4Z{[06?U]1.}ol:+eE8(F~#^NriB>h*x.z#M&23],Xj~zK69B/O>Nep=3?#xk-)(g~
Qfx?yv_d>)o)26ZYe?cvV6F%gqiV`6I#Wa~aQYDqP_{oJ]7B+,Ev'nA3a`k8ub~rgsTp%@]o!Z]+-ji^.]lF+(>.-frqE@2W7N[ZhD~M/!Png;$hPAAc?<J
8Zf#J9$8E#Zs3ycEcX<Z\Jp8k7^JDU>p'*OF]1+>]jFQnegU9s&Raz?LrO^U7A(@UZ/tMrw2?2O=O9Z9!7MLI[XkNz>9&O&s/I1?F\}icGsDZ45PXr1t3o{K
nCR#HR-TTuL<wgL6cfUe`OHN\.{p{PVPQR}9d}u6[NGat}nkJXk#]0@/bnm\+nC@2@<[*)tBusQF|}lJ*G0Rt(8Ymkdy!3ZardHTKyM62V9CuYB4*2n#E4^
45*@,~MVXE:HBHoFXWfeZsV/rK\QG/J-;XE7h`<8.R;t&8`McCU(2.pVg\}I3*cn7$Q8{/ka5g1t,B:?M1|<.P-e=v+\V/TIT_5\Y<g7*^uE:K^z?J(Z!e'K
:HUm2le[F\(>]rIw&5^{FR!}j/Th*a|DjJTC$jWDvMEN[OQg76I8lH{WcyG%5#m}ViIgVDPL^v*#p%PD;'r{ar`@<K[m(e^krtB#-G.b,m+QUU+O`1tJaYRy
vc^]?iYc\ZSC!eX:_@K6wQ]DgM}uTBxv(fx-=(A(Ul4@1{?oF(DLI@/[.MC,P5g-?F30<P8KE/!pXN#!rLYM.>9u!%%Akq9r1r3pqVm~Av:0/hjj')n'NSsE
Al87k~iOI:<3Aw,(?c!aY*xr&mUL*t^;yqG5y=Uhf.GX#;1%9!rH]sCd#d?XLR$W7OI-1K5H{z,2VDRdfgmIk>V]'7w>(f|g@m0|QliY9qy7gv~H3{7ef!))
|kzWX}@8i0$|v8fZo._P~.n/*t\O4JX?.aui&|Nt<2xnjsHM>4A3/Nrjba(uucnXVJ|4QIW9fm1IM~H:Me}u%_r$:E{Og,WJB:M%gWK0>K%;!VH3cJ_F&M
D5XbE.N-lcMfd3Q1C_)f=44qhy',`RTQT/-CE3?E6Kj{M0Se>An]6zGG#PMD7HqQ+Rt@Nm6qL8-[mkJSS>2Ko)XB;oAq#&6e#1gQ[nVgfi&/6^D3%:3!NP
5P6Pz*0B\w%5~}2@/P{gt:0'A2e<\H!9r(5xK_p$m\--LckLdVG'H`FG-}Q}G[G_~=\pFOh:!c\YTWFL,^p1U{x$m&4};w;OE>bAS|K}Qa20gS]!bXQ?^OT
,g}>r4{wu~,R].5FOSlbjI_zOqW#JVWdg'r4[^cI5B}[f(3Pg1Io?'qC=+q}<<'G-\{74FBhUsS9[R=b>({<Au%n'lSqNj,r3o8M<BAEgbc?j%BE%#1KKm
8A,Ln}TDeY>,]${H9xr]Gw/huay.bX6*\*6_g9`m8,w}I7epPYD<$Xg!'>I%w7XJ[Fn^`<tzahu&2I0vaKpfq>ys7>ivP]\(n!0`U}OYtvqH)0nmQsl#)7$
[$2Sm'F1;gPR'`rJ/#PM{$2CsJ{*[+~5tjHR>raZPG~>:L;ugQOK[?%F9qr+\r*Z''^4-cTOt,N8qDdf9i_hM>*r~rBT'#)/lB[TTRXa4ZuXzw4w8EuDu
0)|k-%&><O8Nh9SS:Jgz@\Iga,h<]zMLYHTsvkJO6zj~v'@fS>$~^[$&]%$'C=QZ7ZJ.Ny:^s3Z|^2xNd8kQ4w@!Y8S%FXYze;D.$WWU)l2#M+PGa<MUtsF
y}RE$*f'hCjF*kDhWZANmJ/`miU[MN.d6@L7a^!*Yv#HY~VG|Rg{q0}%OQU/\C=m(~z:xoO\M/xQ3sLpvyHo8#K}%Y',Wj5z\Mys6tGr,bf>siWWXUc|8,5
72M-Y`]DIdamX09Dr2WY]Mq[OM/?2NHiN.r@9vVE*YoQWn12>gT9o9OITxuL1N7%sgEaS-;|F6[mTqGk6g[4*z_qeOim12Z.\g>hR**QB2I/b_>w8n\Xp1AJ
xKVj=^#l*=@AMxnR5CB!%NZ#a$Sj=dM0fk_t}#:_TR}I,`VEi\~5@BrRT3q(KgpQP?|ce(sXQH&ixm{/V;zovXIXZBP1~IjAn'|meboE:KyOiM]D|6n$W
5`\2hp#O$/it[A(W+lee33x^-YQ`^(nS8%fKw'I8<L=OIoIe*+-Jwh+:9`2<Dd30JwJbfd]:e-CB?l|)&`V7MbPhAh+8.;6<vDaR!&m$V$I]+xXv#2f?7U)
?~%Q37!>V/s.gJkZ>{duwj*a+vvNkD@[o?|3[SdA[$cDBWL:eL<HvX+#FsxFNQ\$_NP&N;.mK8C84P][p6vx]SD=p7frk*l&((?`~xRRz'Y-=>':<0r]@CS
r[UrJ-Bgj3hpQ!c.Ta9/{g~dM7oi|lrGF){Mbq3ROE1]4>?YWGN[E``b\$oT\F^l6Ci|$ZG8%hqfVkKaMQZua_kG0@Ofxs,Us|<%W_]nQ[I+c#;)/+bx#
oN2U4O~OVfQc>'#U<NdH*:iEqFOf3+7\&vv=-6K|W2CN0alKsxqK>hsfaU]1>0e=uA>YFI=0IU5IgHT)hBU&XM3m~|4QH4l0fs($eH~4JSJ-nm{bNT[t_o
A5QW[1#0gtBP15k*+%;V07.vw=E)gY1fE:sg@Qtc'%t+~CjJCc+&?9Qva3^bf-e|n:gyvNC=w0S@q+@f_^p7>MJL}<T$|ve^|gw>bp{u+{D@P,Kb)>1^)f*
2Qg)}o)XXp;aS$-EZQERn<eaN<:|\ZJ226SocQ=?Qs#FXo-e1;G%b&HfF%n[1K{[K&MVV//Fc_bm.vehQ1DKngC'x6&Q6E[?r^DcW>d&z<VyA~$wU3-lOi0
G(lUP'|w9Q1`7JbTY<bo82|u2\aDzX:Ev)7<$s(xZgIa>tl:7_G,0>[\rFC;x-&b7|esEs;MU7*~Pe$tic{IM9;}Q$y*Rb?o@riT(Hm|\_yi>CkmT8Tw3Koy
t8YY5a45PO.?E.6i*AAmHa;18SsU/$`/uP0Cs+JeK4[M_!s9bA|~uR_1.ywvUz]Udp`LyK+XcCr<{:vY8NU-u;cwR<ZV~K;=]4@?_CL,&0R)s?MmfJy
|uxX-Nq)'Ua%5T{-xTcYro:5LQwSTDR=n<zmtd6]L^;-^]K#FrjXJUP6>Z)K*Y5XQ5yg5jG+$&~s?D8\daxqiTWG*@paqOv\C1AV'M<nM`w%3c2=A-s7FY
C,S:K'hLTA\!b)K^+B,obq].mcTqj3gJW-(j$ar?>^~0Q.\kK5.[ymJr{~Go#cxGff!:cq`OpFW>LEu%|7##m2NSE$cStPuRdaIfG)!.TI`s.*0^mG7w4
xsR/\vn2$lb)vuPqbk-$T*(}/:vZ;5baXTYLn+20X(nYv1n{</u%ldbb4=9$nDD&X!BxZKam7Q~@X52pz;F$m<!sdYy*9nGOT]n0*eI1YZ3~Qj0<RuvF3
VA@h'u=k00Ut@mXn<_Vq&qSW5*`3\(4@u4ofjx&l7r)Dq:qnXCCU(GYQQ%J-XmQf_B5)5eM1#ECzPbV/X)[^%?<l<F9A[RwH\$NoR&7>wv(qVx1y()d6rE
V6$aYFW;XS#qSDDdy4FLz,TTPc@A3hX%^LYm=Re<z<S_GK4dl=8_}0sRO.9_m?%$?X,81n2nW%TlW}T[=Qm)]p6_8Kj5nU:*85*8(DtQR#KpQ{uGjEFv@2e/
{gE/D)<n3UI.-@h)br0DZ.hdtp~'3NLSNyI^-<ahc>&7__:Dt.:_SVBgrUg4&j.qn4I^>#A).cHMkMXj-2i:/dRoY];5}IZ_t6Z@kEGgld39.Kq>yO4Lk1Ce
vF{862B4!GK7J%jM]875|:yxj7K6AVL6D9B4ac~K3SxdEky?X-9uP1ll'^R]2A-h#eF~5F%PAVU\>M|s*Xtgc,#BC*PvD}Hh}'EOiM<I37Fb:B`T0=W~Mun
K&>4[e.pi;V,h2^*,f&M%%=>jh!Axgs@v6t]qmJ2SX{6OD*=x9h%/=|~cY_&plvY8<`4H{AJr^|5ELtp2>&(mYHM'@;owV7~K:`7ZZYJ\;r)v)|mHTQ>oL^j
52kH%$#&0Nx3VCS|6I?>0H_br9zZ~ystWSKcreZkV#qRWP!o,DL1]QO}gM?8{A>SWVD&?L%|RtT'!'jjF<6)I!P7$2,_iI2>\[:s8rSMoKV_bpDoBcqvl
watPHUsi:H7b8k@c&]khb912xm{S@clIrIy+>CHBZkh&=kKRe.<v4[[^#4`v~D&&7ew'!m.n}((`[3HV%DQ'NZeI0v|Gg_Rb}Myk)4snI[+uqiV~Ty03
d::2inwQW+(pR}]&Tpe5v=m%]DYa6C$_(Qmu[Zn->H1:@I=6^^HKSp~mVBxuKGYk?i9@NfpK{{~`+Z^IBmIT+uYgyq_:W`[K1mGzU*\O:)DrV(/a$WpM
zV>0bT~^sX\me8*kP'9-Wozd.42Tw|!Umej,Ms.[HWinW2s_Eb0|aLe}HfPL;N!lAD,\<.5_#%<K|`0u,,Mvve@3jy>~9Ov/8I3'itk(qA3A(X+1JET3pD7
p?b0S@nKQtZ=*lmkJ=kbd4pweLmI)uyl,2o4@F^&PsG[3d{bORt3IW6xE1,&*+YX>;r%]o$5!0goZ~(U$->CgN[tB,v^+HdtD1=d/Na(1o-q\+a!?:&8v@.8
O\33VGXOr0H[~Pj_Mvd:2S+jm0%:kEI6s@+b9OK,B|nA6[!TNK3!r`R>WF{Y#Mh$lrFS~98e~ME'%.]/7<z%8b+s5,$LqONP;y%FS33|n;IkAJo1Gnu-Hl@
F>&U1qCR1xT;]iHHia4Ryp_IU0zO>h[=TE'Ot_+h],#1`vM2j|Q]Koqp$s6$(]{yP%UE:h<;I\d#Js$m$i91G5usNthgPyEmLm%qTn\`T#UAy]9-cZN-98%9
byMI\.aR1[?{~uM5913G:hpu[IvdY;A&KGNITJ_QnnHFS0D=Xy*1?T~+>[./|?(Ju/:YR]`~{Bmd}On{TKIKzp%A^Y^,&/CpZE%F,W%Ebcc+r0NqoH<MViTh
L<%35W^}_ll?#AP}-nEAito83R&ReUYX8h<>(gYhj%@<cA!hkSs[z{DEzPmrb,^YTzx>7pP,/*^7@}VjY21)7CTCD/7p>sXa#2{xOP=2Q&v:g?KcdW{PP#T&
q%`wnxn;[#y1[_o.0O<=x.isE9J+479ru;F\;!''\p0F0Z3%=l>Qb`avdAMk>3~'<#+<?V5xvNrr$1A:nj+6<4v+,DjpQYd\C<<T!u:hv(qEpVfE@rfQ
Je_sl&n07\#b$D9[l`tLK.-J~xIs?N+4QpP>yLZ*5RS'}RcX-?Tg]LfqOBzNPq\@$]vu5}*00I]}M*)3zodF~<i]u>wUY|%.T5f+OZxA1OrPz'H;-o=QPE@
I`<4D+MS'.b[:b0#fVxjFAzT50$7^H0TthL=vnfd%2>h?4_2/$k)[';MAGJQ2`X(qqkIEO\o~i?XHUBoB[i~I&g~2+[vn8XBu.w/nU*(O;AZHBdtyn)hB
ZLd@sG=;yfUb8CK$Wau{~=v4LjCGydm$DxPNFKe@Yy|719cJgg>r'Z=+6'(LI,%Uf[K^%.`DdMamaf^C|S<.XF]j;0BtRLsFK>~lp%Ub$/PZ3Uz|82Aa%ff
,5do7H5hb=)Pa;\j&iZczavqM#N3[djJ{qvez7Dxlj{'Cqhl}M$v-:._dj1zrG_V[;u^My&|%?r6q9./v'{Dy1fVl[JmZg',Ki%r|6w;!m-0vge!e??`9l
b&vQ\3L<\Jf.{@J)jFp&',YTtny/$rBIo]T9{^8U.4WTjH7mI5's9A#tm(.[JmV12v)G%B:\UGO^d3pz,|w}DevXFJbe~Vo@{E7VZmN5N2}WI@Ju*$%9idi
qTAEwX<{33TI0dI^/JHB`zJnye0lbj;Zbn;0nXo:T}umeE(?pLek7w*BGNHRn]}6k6q{MQ(GmAdCm&sHX6'=[<@Zi'=}l:,q6&{/BA4lzPoP>_\G)S*$:MxS
_r>S^i=)HW6)%k/sWa.hR[iQ6=t~N37,,R`0s3$,-*tJnvU%XOfeEDr+oycFnsI~Rb9xS^[o%~*469e9/'8qm>[QUBQ;*X`xqQ3o}'\upxqwim@(HtV8s*!
1bC'76bWA@'o*Z']#669RVP/!:d4|Nj>$;H`7aq5d7Nx$hdW9p_nti5!/s+hB-E9fCyr6W5REeRF1.D?[(SmQm%zUna.Y7/(-q2|04'[{>UKb%1*ymDqK
kGpIR4Mgfz4[Nyu(7bjRl}A8)+4b9TdI1zR4$7i~RP\Wk;Nlllz$=;_I1<_`(NNloK)y%Q&+OjhJ#Pc`{i>f19{dY]/5%\}6/jj[''1HjVtvM,BxpB:>~6
-MoI6Wr!J.D,P6Ek!]'lQ[swBfPTkyld3X/DM$cc^%aoQ!j'kM.)1R'9Dn*h=]T9<]L^cliiY:[o\RVON8;Pb:Hl!z9dTXS1ZY2,>Fc*xJt\u-(UH\lS6Q
]e&</WI<?CMsXA-EA43.ryz,.i2/f+(EwVNl8_#O6x3,f#\<_ndH~%`tWxiQZVuYF;=]/-a&z_KHw.T'?d!UJF?9f1{?g*?/^}){]OS|sbY&bH3bHhd8];
&?rn=J%8q?S|-:Cvm/9j^Xu7i-_WFgBO=9wr4)UitY3:D_e$\!%U@E0|k@}!!Xq#HK%<$67,2R8*.qkPS4<m?YY;XQ?>]L%I|FB~IY9OS'l5Qq1Hp,K^Pi
n>$Bc{6Ta]4Lu~UA@wZ$^1-6[V:w5'i?/90{6Jk~kZJ/!1+pc5qQIL]:KrT2PzW6F`|@0TFy*,}U4k^4$|eu[m]{,L^6GN=0-/)*E?rU[]U6:V{seO&7($w
_p\<-mlHc'KJlSH%eg=h#M_ZY/n:0i\VU@eN*b:=V!u^\Q`bqXo5s#PSJk01lA[XqCTBmNIS.&wrIJ4fA.|ltj@O~Nx!,%)W\xr:GH[fNsMA,\AW*arhb
ex`S?Cc@|X:9~OwKs_]ZHlkDc1`3G/8.=i1e%P=>Ddc4eJQ-~sgKSA^0Q+`1EDu+~QjZqPd8{7t$Rb=8e})`Pl!g2mAqP>GCU9C2u48hD![#G!?Jc`'MQ3
B;4,6PFU:Z[j7S<M4Ax|@b;W;ft!%;t<Q>jRxIaBdET0'f,h6%um3kZOe7Pn$j/sR|-Hif0x{av!W76>A-6sNYxl7/g([9Ft8IqYh<g,Eg62rYURq,jZzyc
2ZUcq,%5eJ(f[?HZ?w;1UP3U5zGCqUV1k09#J9FL71z8B~k_BTx?0=6p*|{C:I7$NPaPg0.kKSQ/_ru+gC1n(q+czN:-{xaqxP*@-='\4V4#wJg^3>(QkB1
W.3;~H3Bp;Y$9VKg]PpSa9x}+&GOP{vh?6d9u'.jA=A`0q4@*=@K//bG3Co%aWvE=0@S:V5MpI>s'uka('*tX#\B9.~jM|.BrgwHf0|?Pu*vhHBVt}QBU8R{
*on0Mb<>|l73E$+UT(|Tm=+Kb^|hm=SYX-b!5FC/K3<xJ}U,wcE92,,TatbuGDhlGXAjk=Z$B?#\)o$tr2<Or.^ng5)Y5aAmPtE{\Eskc6RnXwaHg{A_R)
T\RMqyszu4jfe`.dKma].pxMx-6tbU^lr!#*#3jl_?X+2sU'f|=EUK=.AuP%NlD342OtH_TFEu)-Nt)LrS4Cvo37X`d=aN(t{%Jh15/2:*(;435pbX16H6
~g0UD)?\q.+U9*'scE$7=/)Xfma]qezF01qyK?UkUP%lb@J8Ycri0%8A'H'w1SVQNCewfup-Up[Cu}@X4-?rSLN2nPw*V*0]'cw|!^j!EfA59H$>[/a%`XT
#SY{}rL_,Ip>m3@o}F_7=q0}';@;sE?_{w9UAzsf^mu7j/c4-K*od:fIYvh+Y+yk?z.jIA'-5cT&WhI\KWk8E(yZ'd5HHE-?-m/{@*RN:F+D4&5ev\l+aXx8
X(=2Hd1@AR1)gr=5VC7cIn.#a~_@WHjJXaw/FL#H[N[Y%]p5yNLeL'UBwmyt=5@25*$kPk]OW0ZbkiZ)q#SSB.'z(:be.TrfZR|%V_Oa6O5k`!K>5I>+SBdM
d#-\AfT^0sME[|G!Z(HSPtnSEm(Eq4Oh.F{+J[~x?b*+:Z{RdAD\=8dn3OawL.Eylk]I}pR!+36%QU{GdN-u0D3lIa~S)Hw`&w$p0c]=YVkAvY}r4MjbayW?
m8[UQl%^jDe*BqV>?kTLq{{S/_+T,:Ay.bA8^15{vRH6$MI)MNgKN7I(6sk?`/Cu8NZ9e^oG'zv#wI$T@[<^`qhl`Sa{pj};EBS~Q.inn({p%Zhh+[R#K~
Y7;b:)E5'M-{f7u0Z4O95[9*=N-\&xVh$r`M$UicL:<D(<J/IX`g/Ue/cwSk&l<H*EF@Cim6vA(Y#RGqo$X~Z+GeDe>{NAGYBg'='qG:r2O?^:Q0#Tx\@N
DKz^TZnR.D@QOuFxe;ib,9#7kW6zzHby\VPXZONwmT!p.o|g8bO+W~:9+iQq}w4I6ZIc58G+'}yh8HA/mzb2kbLUD^B3m9/SY0N%Cf3cpr:D;kZR?`;oZ'tR
dZDNOCGV_zcBPvYZa:Gp)u}aWn]\7RG_aw]9l6N:7]l&0\^IMW@+#YzJek{k#w!JH);Gl=(Hl-PqU1KA^YnS:1QiBvG4Nl+O\G,'LinF>3VGB7KG;lwGSg&<
o\?<bBxd>0n9]9I415b=%'5a?1@-228IhB>p$->S5I\ni=>!U|hy:9DlBEC:8VW}B3og/#a3rekga3]JPRPB,yF(.33$UjuXX<uF<RXq0'WV6y-6}a=Dns^@
/NR-(KBS66hmRQ`f%dkhS(0^MZRv^u<]m:cX@#-z~$CjW,#@a<5xlGs<rG]d`5(os.MMoGJ6'L7Y@m8fFszP9<dIi@'re$L%vb?nW23\ZK:^K([RiHSS|M9
olqF&c>AC8M-KZeu'O!PltEd3016pk8tfGGs4[48F?BeS('h0q23/[.-/?R3wu4aU+e;V/@z00TNv1l[EC5O#vqy+Ns6]@Q/tLXrs+%7Gbt%!,efwe7hi=
TT^u*P/H#{{4b.9N9X:/'+ztL5F^8t&)7nNPR-Q,h}=h=Hw,RR;Q}l#ziuEWzQbu0@XLS@<=/ez.Cq!fP)*U;d<MDeGEE>p[lIL&S6NL@m;0`ih?cH2MKD0
;VNu~QeXBC+HL1<L=*Y0/A!q;[qxbu:*EUYS~TZ4T,fc|7#W(t|n0WQwEk-5ooJNZ[`ytQR/&Cux`t1l{[-bi;;3<_rUOD3\,_vda%U.Vv~?P.6<9o~Q~I
VYT#N-r'{(K'xW;nM@^cGJ{O^B$X;<y)pL2f<AoFi.W;yZ]=Uf%kb@?K_c)t9=K:+d(xgDW6|?tpOMgxj3@r:?/fdeflUF.j7c#u$Y>##@DmT,whgkhp|
ltN$O(,.FF#,/=(zNV{45hv9>:<l=.?O`o+eMvjU&<\TG$WSUCoEe+5lXcvINm$hX;wo)*Yvio@l\7{q`Iv<R+qah@e1A>~!QCitgg\NO-,zdM-kmtDF7N
MRCuD:V}S[E%WKOvsBs+AijI2JQ{6a4qj~ZPW}g%\(\OL:}fi8'EIMCn8)^,G3e|rA&9K+CK}\w^a'bH0xR`^j++.T/|fs^YR&v}W0As\D&7#*u)Yk;19;
t45ReWshM:58rIFos>M4263Sp$1#p0z|!1G{BMm!P!\f]a.^vwQ7PAFIw>K2KsGItCZ@9VMO${1PglPd3s<mYXv;qAY;WrlHhA+?[b!:gq'uaj(\[P%i->~`
mp1}AD&]F+|>4ld{>csM3K^ZZOw\q@[mR~48pra#y2@L#%O(:QRqExiN.zKh2%x%O''}0|`>{?\+q2/wy;bk05=qAgekg6{#k;V6Fi8iI^2Nm-/'dr~Y1-i]
F=)'RCySe4x@$7Hf__itrTb.v[rfbUtilEj/'a)Yw8k<4I%?>!p?JzX@QIX;6]9V
kmm1S{K{u=hXE&K,|x'l<U>_EvrJWqx{Xp{gQ1_8G$|n/PQ`FY48)VG
f]Bym*i%z}}#2o&6W^qzhh$`H:5idphI|Dc>qzG!f`2*$1=aA&?(0B$nw,[9)qh^-X\f*1`}NO@|$Al+w1[K|/e{X!<%d5w0[w*{{)e)v8!YMa;E'n*Ob4
fz/=?gNuFYRK\*|D0\9z*l|4L6:#4*q=0sz*:BT]zO)}9#=r7L*3Z]zwy^VukNl0~c:\`th|_(]THavt3'b0[tVr!:-&H~0\pA:bS%6-~C0:lWW(#o*sh
vg6k-4QmK(f(l!FR~_J.qY3m2$~CF2fFNo*,Dz[!@>9D-L41w[+$UNIXB(%<E_H/lwa5s6.:yP?:7SM1S%pv[*%dbDV,s]]@sgomr2]<[:08?GlV4o+Y7#
g{OQQsX|8]knygRK5dE:40?UI5PTzaeP.9&1A{]`i}@_fEC#89h,Wt7ak5-DAT+\^8L/`BB`gTEv4;kix#83XU)D#]E<6,I3CccYSCNn[:sX}s\=N%\Vl'
qwu@ZNUaXOG&*7BehRFV+3rid<@/AyDf>L@~6{+'|e78.Jw#j{I2!2#.ati'Ew-7V$ZVt+|DY$e;zy0f_eaT=+aP<v]7?Bi39NU*M^}W&!NQ]!Sb?(QBW6
R+QpoN0t!zbsi-$%X%#\>'':0r*YpPO8nfvO<dh~6^fq|`%g=+O<bjzdzk>NHGqaIyEM~,}T&s25hFH6F.Vc`ukJYFFe7eJxobXhj)Scjo?gF.pm27]4a,!
|1-PW5w!v8K=D5=+x;g2<R|u|m=go(yc9(e]Y+Dhdkp'>50b6hO]$&4z^;sD_Cp[I,]gFPN|92V_7,5m.28D'yl+p)O4Qrzpd(Z&#l0&{m]?Jn)wVM[
LVE{`CqD2Br4&MB\7Z!hb|d8;[Tj=30k}1qT+/-tc>GxS|`]<IeV+7.:rA1.GTvZ&8pbO*a_%B65Qk*Ta-xj;i/&%e7Y{ky#~wVCNd{30=+o5XB.2kvW,Ze=
~2h95qcC/|>i/M|DERk:p#p{g`c;9<eT01l,v.&<_i^kVT*RR7OB82.I8<8U)20cCU0y_VV=ux~kk-1<&h{?%)r[JXM,^*.jb\@f}>VH_-RZD%/K7(,D(5=
dW=R[]6%6Eo=CV$WU;@H9iKKGk)o~|{,G.Tcw:,rwUGG*KPE,QcMzgDl^'ArCJ'c[p^tO`#@28^Bw0,r?N-?}%Xf:m%j#oQ]EKL|w{9fzsx,{^WoR5*:F[9
uS@>a9<\[$\Vc(,1o_.&AakCc'lvnKH)T1{G,lCkYFekGw9>Wm;CGwgVbKdjUU4?XL;b4H5,8]RCY<B~eW;[$T+PoK{mmGR3QzVvX{{|\L@^t^!n#?rC/dF
VrOt#i2Tg`qFkyJ&gaKAsz$~&PF;&D^!UE@;(d*>Y5,wh-C|3L'cJ<`88Xd3]mOyv|=XIo[SZp8pH82=mwv\`^T{xRDf`Gwr9XX&m'InvCr&V]aC-h7dXmLD
$iG.>[l4gz$=>($wL;<%%ZG>z_{-c;a.(?$@]Nal7}`Q_/$m/R*[+1k{g]&qeP]a?_3ncF8tV6#J?wRNP;(0mB\Gi{rzNAWD^T]NY9_sGj@=1'^(+.9NhD
|c`UC<Y5\nzbv0@lIZWy~q]5&*>to-||p'%`dNy2lG$S/sM|&eJ`$.NG!{`)=;{:f6(MPN?V}7q!:FVF|y{]Vdt?&@8J'0Lofmp6@}\i&WIww'Q\tD3P,1~Z
QC~tRjFN-Hy&WY!;N6>[mK3wwp-mJTy(H`?<_25i<~gF=cU\=[2E|QY4{}D;C}AM^]}1CL&xrNa|=Z[V(0|;|f0uBG0`2^6,>PEUtz4tH;vFcBtxQ!j#W#F
ts,#e-Bd:YNRMMT1|9S\qP013{as&]l9]MMWYCK30[hr!UUBh'm3+Uku<,V6b%ZDf/o/(0!K_pzZ.4IAHt8WJ=j>w6<\Lgx-Kt4|n:Oh*fFrN8<d,1L^A|DZ
L2r31{8M<8=n7dyNtj'YGr4QJplX`s)~%4G^$g/,)'N!9>Q|8ZEELurFjRGmv1\ft$p:;5k?)#H]1Iw~m>=/U=00]x)i}T%b]5jpJ:xL`c5lKNz{C,U6OA?
LYUyO`crPL`t8T=]`zdMmhaE+s;ML(d!up%@x%dz%~K^yG3~<A7Woo|OS[P%3TZ_9D2LotLn^'22!x58'H~]DOShq^jZ&cRq_}/R*TOX<Y%#'C~_U*GBxsy
<s{P(`NPe\%;l1^G`7b{.R1()g1i7^\t-T&dIjdeUnrFNNT${<UB}[jLQ#E~&N|]xXvLkK5@AyvLOl:~S|dO+lP6dq4~WP~!ot/r7t:/O[0[m}/%31M~O@
FlKe,Rfx#FusV^I}8m\~S@LB.`QPQpctI(Uh^xEIm-+<ya|s8hVL6B9~RlWfag_?WW1D54o\_tT|Z|j09yPL8N'EO?p)m`.+wKbqFKi)z}GP@F62780%TH
j+(,ie@18rC0xG{h]nlA56>mk[I(1%#DCNv*5+\LdOG!c9ZwX;bR%&W<d>?4XB]y@(8!Do.V?hX'^:]D*ks.dozl4oyQAl2,lt|(M2Nrs!fjK8cqLJ/C>A
@MMLwg&_F#rUu<A#^VxbOBpq|*qMOv:e#$rFbZJ9J=|=JY^?>A^x\~p;}W6=tFl,!('}>x;pzy_\%jMdnSZAd}ygq=SDedJ0d2QfFJcO`?s/[Gy1$*Kf[F)
VzipLUbN@n0FA4a(/T7py]+&,J(Q)N^ZOg;w&Hc]m]|W\i}1wN8k6goRX0E?s5`QpX5Ln+sb{3F?3zOG,BYwi&8)mEu^kE#5o;IzP^24b;1-%YFv7W@l.$7
!6\/:d^gW+z`sr4|}TyQ!\!/kJx1S?6.CtB:fVy%MkmVF#4cO<U$ZI_0KUbM-e-32.;|WSdo;hu!1zS$t=Q$92]@5%}AWVlRWwvLGfb&fHg,CL&etG7_?ivh
yi!RP!RnLN8j'-De6ml7=5>-_[Bb+E4~k$&8B<[kp&R5UaC]L~Ygc_,k5!e:9gjUMGp2Vk?!op+wES}blqXSI-bb_h`k&bqg+qe:iSSLQ7]j[)Q@NHah3(
V8:e{+{=^^PFlA|7|c9`0V.)5bt9M`xX0tA}FPUd@f(Yb%:8n.adaiyPO'_qRQ4~Czi7rZF`Z!=dm@.#g|:a@SP6(0kUw@Kq^;JWLWT<bLiLz{0h+IMze4
3[0T:,JiGl6t]yUPz,/uVAVoG0{&N)Dnsq,]0%tj~1Tsh!]0B}AOK[M:~>207L{7z#jS;+}P,JT<=WhgYl`~iF*n&11zVoH+UpykU$<>{u?JX{s#cgq+F%
h':%heqKw2TnN.{;ef:%vOrC}P%fC}$qTD~|l'jdZ_d!`fkF~G(=jYGQ%6,7qH}8djt`LM$J^Mk@DUv|yy^TNo]KK7uAq@-wFclON8DL>IJFz!v7s9d**2X
Aa6u84t+u_#e=J/mS2)tuYvqWVF^Ad><A?h@;y6DnK.qID0=RLgGFP5M(Mi8_.J|?3u+NpNu|i=_}$@D<U~F:0iyQIkqdTQjQC%m.lW,/L^Qn73Q/wIYuZ
n/6}eB042.{#J!&?b~F'M;(t7|gxm$28qV)<3Z9DRhF[JwB]-AMC1wT4m36?2f~v)eUE!G4)Wy)t<{GoUll4rJ4>m-ZsXP*NKmB52VM\p,Yjp)~?hWz2L2P
3Knw{X/2cc6|@O<I10t[1q6lir$^I)I2E>1e.h5h50_N[hj8i,u4s}98rsR0fpYI[han`a-knr1vt`#e]1^P|QpHb\zuc]s%!+qz.VS8uFwV()9B'Svp
_KRG&;9fNEwE:;+O!V37pQL[$z[+6FxyIv&P6dV&RM+>iiL/JOAp}`&#:h-qv[lj/F2K=J(u=|d:Hc9*mn@v[iD$F}8L!J(Xt'.54D{_0=Vo3*)-dAqbx1
$HE:O4caI}qg!MTquJ|5ab}c~^glHh`GTB<p=.@|Dn)aJU?awCI,~M0^W7lHWU=lL{a<tZ?}[FB|s\},C]GH1UNk3X(D~B8_j`nT~0[0S2?d)QD[oCXZAYaV
LZT),p#Yr'zachDRDO0Lr,k00^)=Y^&(X,SH^uNVQ!*M~Z'm170;ToQyNkjN08b\0=U;_!<|8MLeH;j/g.A&Zcd[-]:qn7eYE#8GZIh<LU|(2Yo`iXYpB
u=@]`=Jfx*#<cAADcX<}]r8{cQ+_=01q3>X|`#qzt>v[*%e:BO]pOIA9cf}$RV^:)h+dgq@?fM'L~dQ;q8rLJ>)W4lEMx<x+buU><.5njhCeL=MZxv$lM
k(Gp(JQ*,q0S9hBQu8_Gp5.O9S!]n#L99,ea;_E8#xe17<Bs9RXaodGm&~&X./KW;5a-a?$WYmTcTu<z{B;{K>[*HA#E0Up8RBVK$/R0ji%,?dM|7W5Xpb
>[-I&3u)'aA58mBxzX2ySbd}M]|eay;}=W-CY{\^S8.!YvGnjg%{lJUDO?[.&vxeq?GHFX'$aerx!diC;e>Z:?iRpB<Gx}Y3zIt/{*B6O%k,%}+aGZXm
T#/.|cC~WVCj%9o1e5K\T>S&CEh{a*]5UBVBr9^{+X26G9Vl>oXsLYo+tO*48(@Ae:pic75YIUw&O<}iMCs:6~6>r5C{Q3LwJ.zNjRVg\q{R(}AZ|lF0cC\p
\?$DP%PU`Z;oQAh[)neBo2['gGB$qb'ULW9j0]#Mn`hTR}}_{A(Hph=:vxurp?I-'hk&@];0N*Rdi&S2-*:9Rwe%30TGqVS4A};3a!(@+VL{E/dY?0f[Bjvg
tqRfnGUA%FLWlNF,%1ma%H<8k7Pcc4AR2I@I?=UXq!;1={rcgx(i`gkQBwDNPjSr)RwFn#VZJ[TgKgS#bdGf\_Oq{/Pc'0(S/>h]eA*<PpfzdXDjd,v,sGiQ
@[^Dw6q5q8tm9tZ>W[}(nf%^z/;/]^S_FM~y/|z7F{*KQ-8#;>!{8wO5|XZxuC4<'@a'<Fr~E:scL:uodq%m68_1_q_@hps9v|mms^q,NFvT0}ekht[HsCo
RS!Hq8!jk..p$wK!;<T^xK->x|k&&BJ&|3zq^f\HAOP:t0moi3JW~fdMV-F>d8eZuo%Wqs~+`]CfYk,ie'!o7{VXv1oL>,,R12so6n1w57+uWf][<Y.
B^l|cO_%EX}p&]`D4.e4Wl2JJ{g^\0:^f(YaHZ}rG?fFk_fR[d#';KX5:xne\KMz,tVa@WbUL8FMR8a`2lJXqBa[Q_|TbMw}fHUf\g!US`^!p1HxHS!am8r
PHH^wXwY.Z{~?*P%K6E&fP^QLfKUs\/^0*Dy+v<-^wsR'#!9:9GHX5$vZ*h31R#+.-vD_$M&'y2=g2^!Bc[c}lGac$,Y<`l1RMmxa:xzrHU@_A/}Spm5T
SxvH.txDwR]rze^hNCsM%3bW4!KryCG}F/.Ad:kJ_K)P.&n@xE#.J*jA#yVTTl&*|ebOJRc.7Wb]Ed]`bu}F2v{HeKMXT&c3|G7`FfI+N\=vUZXL@b@c,zV
4Li-\]e6^>w'2FeBRrOGkF0~#|ynz>eU&R6|!4])Iv[BZbog&'LLt`Ur8^c`s%{9qD-Lv1HNbR:z=@CT9U4?k`g_vTyN;Llyw2HOyka-bwIX;1^sn+'Y[W
QtQY5=9Lyt^Fp@`T,4t`*nnc@_=XWs4O3kZ(Mlrr'Nx\G1XyBBV{z<Py_H6)8:-za}fZSctnwX!G=-r4#n$.\6W|PV3U(Q*/a~oP&;M&e}H\PhGV,<FSn5&
1s<&H~'%o\QI/g~r>uJZNx$gH}I;[Ec;U@S\<1,MEO7tJF?CX7jeK.#Lu2d=qspC]7*VA/`6%Lan.^9])wVko>HL3:DM.c%8o1/xGzW3AS.fD4tLtm*s_i
Ey%l%Tbzw?/Tx<FI^P9u6?At%)x^mwc\4%QA\2uQ2#[m'p_c_v*~CGEx@5=7.`UeT\*)c=;oj./k{M?#]m:_*K_;N=KOn}=`)cya<7u*QR6B'0ee]Xq6v=5m
E:S8'?tL_y\$h#TG6>q^KfnpNN~L[X&;;OHc1M&x?s:H=C^?pphp~R1klwmP4Txu(w7/rp+DlEMb@pkq?
"""


def unpack(text, sizes):
    """Whole numbers from an adaptive arithmetic code written in 94 signs; one list for every size."""
    digits = (ord(c) - 33 - (c > '"') for c in text if c > ' ')
    span, code, odds = 1, 0, {}

    def bit(key):
        nonlocal span, code
        while span < 94 ** 6:
            span, code = span * 94, code * 94 + next(digits, 0)
        p, seen = odds.get(key, (.5, 2))
        cut = int(span * p)
        yes = code < cut
        if yes:
            span = cut
        else:
            span, code = span - cut, code - cut
        odds[key] = p + (yes - p) / seen, min(seen + 1, 400)
        return yes

    out = []
    for k, size in enumerate(sizes):
        row = []
        for _ in range(size):
            n = 0
            while bit((k, n)) and n < 9:
                n += 1
            if n > 8:                                                             # a large number: 9 + what follows, by its length
                more = 0
                while more < 40 and bit((k, 'long', more)):
                    more += 1
                n = 1
                for _ in range(more):
                    n = n * 2 + bit('low')
                n += 8
            row.append(-n if n and bit((k, 'sign')) else n)
        out.append(row)
    return out


def picture(strokes):
    """The line in PIECES equal pieces, spread on a square grid: how much ink, and its direction with the angle doubled,
    so that a stroke looks the same drawn from either end."""
    strokes = [[(float(p[0]), float(p[1])) for p in s] for s in strokes if len(s)]
    if not strokes:
        raise ValueError('no strokes')
    xs, ys = zip(*[p for s in strokes for p in s])
    unit = max(max(xs) - min(xs), max(ys) - min(ys)) or 1.
    if not unit < 1e300:
        raise ValueError('a point is not a number')
    lines, total = [], 0.
    for s in strokes:
        parts = [(a, c, (b - a) / unit, (d - c) / unit) for (a, c), (b, d) in zip(s, s[1:]) if (a, c) != (b, d)]
        for a, c, u, v in parts or [(*s[0], .02, 0.)]:                            # a dot is a very short line
            size = (u * u + v * v) ** .5
            lines.append((total, a / unit, c / unit, u / size, v / size))
            total += size
    points, i = [], 0
    for k in range(PIECES):
        at = (k + .5) * total / PIECES
        while i + 1 < len(lines) and lines[i + 1][0] <= at:
            i += 1
        start, x, y, u, v = lines[i]
        points.append((x + (at - start) * u, y + (at - start) * v, u * u - v * v, 2 * u * v))
    xs, ys, *_ = zip(*points)
    scale = (SIDE - 1 - 2 * EDGE) / max(max(xs) - min(xs), max(ys) - min(ys), .02)
    left, top = [(max(q) + min(q)) / 2 - (SIDE - 1) / 2 / scale for q in (xs, ys)]
    ink = total * scale / PIECES
    grid = [[0.] * SIDE ** 2 for _ in range(3)]
    for x, y, a, b in points:
        x, y = (x - left) * scale, (y - top) * scale
        i, j = int(x), int(y)
        x, y = x - i, y - j
        for at, much in ((0, (1 - x) * (1 - y)), (1, x * (1 - y)), (SIDE, (1 - x) * y), (SIDE + 1, x * y)):
            for g, value in zip(grid, (ink, ink * a, ink * b)):
                g[j * SIDE + i + at] += much * value
    full = [max(1., q) for q in grid[0]]
    return [[a / b for a, b in zip(g, full)] for g in grid]


times = float.__mul__


def slide(plane, side, weights, width, stride):
    """One layer of the picture under one small window."""
    h = width // 2
    rows = [[0.] * (side + width)] * h
    rows += [[0.] * h + plane[i:i + side] + [0.] * h for i in range(0, side * side, side)] + rows
    window = [weights[i:i + width] for i in range(0, width * width, width)]
    return [sum([sum(map(times, w, r[x:x + width])) for w, r in zip(window, rows[y:y + width])])
            for y in range(0, side, stride) for x in range(0, side, stride)]


def mix(weights, bias, planes, old=()):
    """Every new plane is a weighted sum of the planes; what comes out negative becomes nothing."""
    n, dots, new = len(planes), list(zip(*planes)), []
    for i, b in enumerate(bias):
        w = weights[i * n:i * n + n]
        plane = [sum(map(times, w, d)) + b for d in dots]
        if old:
            plane = [a + b for a, b in zip(plane, old[i])]
        new.append([a if a > 0 else 0. for a in plane])
    return new


def load():
    """WEIGHTS -> the numbers of every layer."""
    sizes, planes, side = [], 3, SIDE
    for many, width, stride in LAYERS:
        sizes += [planes * width ** 2 * (1 if sizes else many)] + [planes * many] * bool(sizes) + [many]
        planes, side = many, -(-side // stride)
    sizes += [planes * side ** 2, planes, planes * (len(BASE) + 3), len(BASE) + 3]
    return [[n * step for n in row] for row, step in zip(unpack(WEIGHTS, sizes), STEPS)]


def think(planes):
    """The network: one score for every base character and three for no mark, voiced and plosive."""
    layers, side = iter(NETWORK), SIDE
    for k, (many, width, stride) in enumerate(LAYERS):
        window, n, old = next(layers), width ** 2, planes
        planes = [slide(old[i % len(old)], side, window[i * n:i * n + n], width, stride) for i in range(len(window) // n)]
        if k:
            planes = mix(next(layers), next(layers), planes, old if stride == 1 and many == len(old) else ())
        else:                                                                     # the first layer: a window for every pair
            planes = [[max(0., a + b + c + d) for a, b, c in zip(*planes[i * 3:i * 3 + 3])] for i, d in enumerate(next(layers))]
        side = -(-side // stride)
    window, n = next(layers), side ** 2                                           # one number for every plane
    planes = [[max(0., sum(map(times, window[i * n:i * n + n], p)) + b)] for i, (p, b) in enumerate(zip(planes, next(layers)))]
    weights, n = next(layers), len(planes)
    return [sum(map(times, weights[i * n:i * n + n], [p for p, in planes])) + b for i, b in enumerate(next(layers))]


def read(strokes, only=None, count=10):
    """The most probable kana with their probabilities, the best first. `only`: the characters to choose from."""
    score = think(picture(strokes))
    found = [(score[i] + score[len(BASE) + m], c) for c, i, m in CHARS if not only or c in only]
    if not found:
        raise ValueError('no kana to choose from')
    top = max(found)[0]
    found = [(2.718281828459045 ** (s - top), c) for s, c in found]
    total = sum(p for p, _ in found)
    return [(c, p / total) for p, c in sorted(found, reverse=True)[:count]]


NETWORK = load()


def numbers(text):
    """[[[x, y], ...], ...] -> lists, by hand: nothing in the text is ever run."""
    stack, word = [[]], ''
    for c in text:
        if c in '+-.0123456789eE':
            word += c
            continue
        if word:
            stack[-1].append(float(word))
            word = ''
        if c == '[':
            stack.append([])
        elif c == ']' and len(stack) > 1:
            last = stack.pop()
            stack[-1].append(last)
        elif c not in ', \t\r\n':
            raise ValueError(f'{c!r} in a list of numbers')
    if len(stack) > 1 or word:
        raise ValueError('the list does not end')
    return stack[0]


if __name__ == '__main__':
    try:
        with open(0, encoding='utf-8', closefd=False) as lines:
            for line in lines:
                for strokes in numbers(line):
                    print(*[f'{c} {p:.3f}' for c, p in read(strokes, count=5)], flush=True)
    except (ValueError, TypeError, IndexError) as e:
        raise SystemExit(f'expected [[[x, y], ...], ...], one drawing a line: {e}')
