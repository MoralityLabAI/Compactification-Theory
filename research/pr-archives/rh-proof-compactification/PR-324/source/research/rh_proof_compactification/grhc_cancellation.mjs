function compactCampaign(){
  const ok=(b,m)=>{if(!b)throw Error(m)};
  let checked=0,compact=0,readable=0,joint=0,tight=0,jointTight=0,compBetter=0,readBetter=0,ties=0;
  // All budgets signed H,R; nonnegative L,I,B; arbitrary coverage including n=0.
  for(let d=1;d<=6;d++)for(let n=0;n<=d;n++)for(let H=-6;H<=8;H++)for(let L=0;L<=3;L++)for(let I=0;I<=2;I++)for(let B=0;B<=5;B++)for(let R=-5;R<=12;R++){
    const h=H-R+L,delta=d*I,comp=d*(H-3*L)<=n*h+2*delta,crude=-h<=B;
    checked++;
    if(comp&&crude){ok(d*R<=4*d*L+(d-n)*B+2*delta,"compact bound");compact++;}
    if(comp&&H>=0&&n>0){ok(n*R<=d*(4*L+2*I)-(d-n)*(H+L),"readable bound");readable++;}
    if(comp&&crude&&H>=0&&n>0){
      ok(n*R<=d*(4*L+2*I)-(d-n)*L&&d*R<=d*(4*L+2*I)+(d-n)*B,"joint");joint++;
    }
  }
  // R,H scaled by d*n for exact rational sharpness, avoid floating-point.
  for(let d=1;d<=16;d++)for(let n=0;n<=d;n++)for(let L=0;L<=4;L++)for(let I=0;I<=3;I++)for(let B=0;B<=7;B++){
    let R=d*(4*L+2*I)+(d-n)*B,H=R-d*(L+B),h=H-R+d*L;
    ok(h===-d*B&&d*(H-3*d*L)===n*h+2*d*d*I,"sharp compact");
    tight++;
    if(!n)continue;
    for(let H0=0;H0<=5;H0++){
      const den=d*n;
      const capC=n*(d*(4*L+2*I)+(d-n)*B);
      const capR=d*(d*(4*L+2*I)-(d-n)*(H0+L));
      const r=Math.min(capC,capR);
      const h0=Math.max(den*H0,r-den*(L+B));
      const q=h0-r+den*L;
      ok(d*(h0-3*den*L)<=n*q+2*d*I*den&&-q<=den*B&&h0>=den*H0,"joint sharp");
      jointTight++;
      if(capC<capR)compBetter++;else if(capR<capC)readBetter++;else ties++;
    }
  }
  // Omit crude bound: zero coverage leaves R unrestricted.
  ok(1*(0-3)<=0&&1000>4,"missing height");
  // A signed H is valid in compact derivation; readable nonnegative-H shortcut is invalid.
  ok(2*(-10)<=1*(-10-10)&&10>0,"signed main height");
  // A compact inequality with n=0 can still control R, with -h bounded.
  ok(2*(0-3*1)<=0&&-(0-4+1)<=3&&2*4<=2*4+2*3,"zero coverage");
  return {schema:"rh-comp-03-cancellation-v1",checked,compact_premise_cases:compact,readable_premise_cases:readable,joint_premise_cases:joint,sharp_compact_witnesses:tight,sharp_joint_witnesses:jointTight,joint_active_bounds:{compact:compBetter,readable:readBetter,tie:ties},controls:3,scope:"Exact integer/rational scalar consequences of abstract lattice comparison; no arithmetic-family admissibility or Lean kernel claim."};
}
console.log(JSON.stringify(compactCampaign(),null,2));
