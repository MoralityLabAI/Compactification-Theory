function pilot(){
 const need=(b,m)=>{if(!b)throw Error(m)};
 const parity=x=>{let b=0;while(x){b^=1;x&=x-1}return b};
 const rank=rows=>{const piv=[];let r=0;for(let x of rows){while(x){let k=31-Math.clz32(x);if(piv[k])x^=piv[k];else{piv[k]=x;r++;break}}}return r};
 const rng=seed=>{let x=seed|0;return()=>{x^=x<<13;x^=x>>>17;x^=x<<5;return x>>>0}};
 let counts={systems:0,states:0,per_twist_checks:0,strict_gap_systems:0,full_rank_systems:0,local_rank_sum:0,common_rank_sum:0,max_local_rank_sum:0,rank_redundancy_systems:0,negative_controls:0};
 for(let d=1;d<=7;d++)for(let seed=1;seed<=96;seed++){
  const rand=rng(104729*d+seed),m=2+(seed%5),mask=(1<<d)-1;
  const matrices=Array.from({length:m},(_,t)=>Array.from({length:1+(seed+t)%4},()=>rand()&mask));
  // Designed controls: repeated local certificates in a subset of roots.
  if(seed%4===0)matrices[m-1]=matrices[0].slice();
  const rs=matrices.map(rank),r=rank(matrices.flat()),max=Math.max(...rs),sum=rs.reduce((a,b)=>a+b,0);
  let common=0;const local=Array(m).fill(0);
  for(let x=0;x<(1<<d);x++){
   const checks=matrices.map(M=>M.every(a=>parity(a&x)===0));
   for(let j=0;j<m;j++)local[j]+=+checks[j];
   common+=+checks.every(Boolean);counts.states++;counts.per_twist_checks+=m;
  }
  need(common===1<<(d-r)&&local.every((k,t)=>k===1<<(d-rs[t]))&&max<=r&&r<=Math.min(d,sum),"uniform intersection rank");
  counts.systems++;counts.strict_gap_systems+=+(r>max);counts.full_rank_systems+=+(r===d);counts.local_rank_sum+=sum;counts.common_rank_sum+=r;counts.max_local_rank_sum+=max;counts.rank_redundancy_systems+=+(r<sum);
 }
 const rankA=rank([1]),rankB=rank([2]),common=rank([1,2]);need(rankA===1&&rankB===1&&common===2,"different kernels");counts.negative_controls++;
 need(rank([1,1])===1,"redundant local constraints");counts.negative_controls++;
 // Affine constraints x1=0 and x1=1: each individually satisfiable; no shared witness.
 const local0=[0,1].filter(x=>x===0),local1=[0,1].filter(x=>x===1);
 need(local0.length===1&&local1.length===1&&!local0.some(x=>local1.includes(x)),"affine common witness obstruction");counts.negative_controls++;
 return {schema:"grhc-uniform-subspace-v1",counts,scope:"Synthetic GF(2) linear local constraints and affine negative control. Not a model of the full GRH adelic index certificate."};
}
console.log(JSON.stringify(pilot(),null,2));
