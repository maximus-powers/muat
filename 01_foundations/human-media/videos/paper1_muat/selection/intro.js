/* The first section is time-based, so scrubbing and offline rendering agree.
   The two-branch example is f(x) = a max(-x,0) + b max(x,0) on [-1,1]. */
function drawIntro(k, p, g) {
  const {bg, ink, dim, grid, gold, orange, blue, green, red, serif, label, text,
    eq, title, note, column, line, rect, dot, curve, arrow, group, mix, ease, num, raw} = g;
  const cyan = "#68d5e8", lemon = "#f6ec66", panel = "#16202b";
  const show = (n, start=0, span=.12) => k < n ? 0 : k > n ? 1 : ease((p-start)/span);
  const middle = (x, y, s, size, color=ink, weight=400) =>
    text(x, y, s, size, color, "middle", weight);
  const heading = (subtitle) => {
    label(66, 50, "MUAT    /    PAPER 1", gold);
    text(257, 50, "§ 1    " + subtitle, 22, dim, "start", 700);
  };
  const stroke = (x,y,w,h,color,dash="") =>
    raw('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+
      '" rx="14" fill="none" stroke="'+color+'" stroke-width="2.5" stroke-dasharray="'+(dash||"none")+'"/>');
  const transform = (x,y,s,draw) => {
    raw('<g transform="translate('+x+' '+y+') scale('+s+')">');
    draw();
    raw("</g>");
  };
  function net(x,y,size,color,lit=0,hidden=false) {
    transform(x,y,size,()=>{
      rect(-76,-57,152,114,panel,14);
      stroke(-76,-57,152,114,color,hidden?"6 7":"");
      const layers = [[-21,21],[-37,-12,12,37],[-19,19]];
      for(let i=0;i<2;i++) for(const a of layers[i]) for(const b of layers[i+1]) {
        line(-49+i*49,a,i*49,b,grid,2.4);
        if(lit>0) group(lit,()=>line(-49+i*49,a,i*49,b,color,1.6));
      }
      layers.forEach((layer,i)=>layer.forEach(y=>dot(-49+49*i,y,5.4,color,panel,2.6)));
    });
  }
  function point(x,y,c) {
    dot(x,y,16,c,c+"20",1.2);
    dot(x,y,7,c,c);
  }
  function graph(cx,base,dx,dy) {
    for (const i of [-1,-.5,.5,1]) line(cx+dx*i,base-dy,cx+dx*i,base,grid,1);
    for (const i of [.25,.5,.75,1]) line(cx-dx,base-dy*i,cx+dx,base-dy*i,grid,1);
    line(cx-dx-14,base,cx+dx+14,base,dim,2);
    line(cx,base-dy-14,cx,base+12,dim,2);
    for(const sign of [-1,1]) middle(cx+sign*dx,base+35,sign===1?"1":"−1",24,dim);
    middle(cx,base+35,"0",22,dim);
  }
  function branch(cx,base,dx,dy,a,b,color,width=5) {
    line(cx-dx,base-dy*a,cx,base,color,width);
    line(cx,base,cx+dx,base-dy*b,color,width);
  }
  if (k<=2) {
    const edit=show(2,.14,.55);
    label(68,72,"MUAT    /    PAPER 1",gold);
    text(65,251,k===1?"How many probes":"Could an edit",68,ink,"start",400,serif);
    text(65,332,k===1?"to copy a model?":"take fewer?",68,k===1?cyan:green,"start",400,serif);
    line(70,389,155,389,k===1?cyan:green,4);
    text(70,452,k===1?"One probe gives us one answer.":"Keep the left side.",29,dim);
    if(k===2) text(70,494,"Replace the right side.",29,dim);
    graph(931,495,232,307);
    line(699,249.4,931,495,cyan,6);
    if(edit>0) line(931,495,1163,372.2,dim,2.5,"8 10");
    line(931,495,1163,mix(372.2,495,edit),k===1?cyan:green,6);
    if(k===1) {
      dot(699,249.4,9,gold,bg,2);
      dot(1163,372.2,9,gold,bg,2);
    }
    group(show(1,.22,.18),()=>point(699,249.4,gold));
    group(show(1,.56,.18)*(1-edit),()=>point(1163,372.2,gold));
    if(k===1) {
      const z=mix(-1,1,ease((p-.18)/.62));
      const x=931+z*232,y=495-307*Math.max(-.8*z,.4*z);
      line(x,495,x,y,gold,2,"6 6"); dot(x,y,5,gold);
    }
    line(68,614,1210,614,grid);
    text(69,665,"From Observations to Weights",28,ink,"start",400,serif);
    return;
  }
  if (k<=5) {
    heading("Weight-space learning");
    const read=show(3,.22,.18), request=show(4,.16), generate=show(4,.55,.2);
    const remove=show(5,.05,.25), test=show(5,.39,.22);
    title(["The weights stay hidden","The hypernetwork writes new weights","The output model runs on its own"][k-3]);
    group(1-remove,()=>transform(314*(1-show(4,0,.18)),0,1,()=>{
      net(218,360,1.13,cyan,0,true);
      middle(218,471,"Subject model",28,cyan,700);
      group(read,()=>{
        for(let i=0;i<2;i++){
          const y=334+52*i;
          arrow(62,y,122,y,gold,2.6);
          eq(93,y-12,i?"1":"−1",gold,21,"middle");
          arrow(316,y,535,y,dim,2.5);
          eq(414,y-10,i?"0.4":"0.8",gold,24,"middle");
          const f=ease((p-.35-.17*i)/.28);
          if(k===3) dot(mix(320,528,f),y,6,gold);
        }
        middle(421,441,"Answers",22,dim);
      });
      group(show(4),()=>{
        net(640,360,1.13,green,.45);
        middle(640,471,"Hypernetwork",28,green,700);
      });
      group(request,()=>{
        middle(640,216,"Request a copy",25,ink,700);
        arrow(640,233,640,283,green,2.6);
      });
      group(generate,()=>{
        arrow(739,360,965,360,green,3.5);
        middle(846,336,"Weights",23,green,700);
        if(k===4) dot(mix(746,955,ease((p-.56)/.24)),360,6,green);
      });
    }));
    group(generate,()=>{
      net(1065,360,1.13,blue,generate);
      middle(1065,471,"Output model",28,blue,700);
    });
    group(remove,()=>{
      rect(54,185,898,336,bg,0,.89);
      text(101,315,"A new input",31,ink,"start",700);
      eq(101,392,"x = −0.5",gold,44);
      arrow(386,363,959,363,gold,3);
      dot(mix(397,951,test),363,7,gold);
    });
    group(show(5,.71,.13),()=>{
      middle(1065,235,"Answer    0.4",31,blue,700);
      arrow(1065,282,1065,250,blue,2.5);
    });
    note(["We choose the inputs and observe the responses.",
      "One request might be a copy. Another might be an edit.",
      "The output model must also work between the probes."][k-3]);
    return;
  }
  if (k===6) {
    heading("From observations to weights");
    title("The Meta Universal Approximation Theorem");
    const fade=show(6,.18,.23);
    const left=[.8,.45,.6],right=[.4,.9,.25];
    left.forEach((a,i)=>{
      const x=248+i*392;
      graph(x,467,143,188);
      branch(x,467,143,188,a,right[i],dim,3);
      const edit=show(6,.55,.25);
      group(fade,()=>branch(x,467,143,188,a,right[i]*(1-edit),edit>0?green:cyan,5));
    });
    middle(640,218,"One hypernetwork for a family of subject models",30,ink,700);
    note("How accurately can we copy or edit every member of the family?",gold);
    return;
  }
  // The vertical axis follows Figure 1. The right column asks what a
  // collection of observations determines, with a different premise in each row.
  if(k<=13) {
    const exact=.6+.4*show(8,0,.15), neural=.55+.45*show(9,0,.14);
    const yoneda=.54+.46*show(11,0,.12);
    const focus=show(13,.03,.16), filled=show(13,.48,.18);
    const left=88, right=565, top=112, bottom=391, w=438, W=660, h=234;
    const activeLeft=k<=10;
    const cell=(x,y,width,active)=>{
      rect(x,y,width,h,panel,14);
      stroke(x,y,width,h,active?ink:grid);
    };
    label(55,46,"MUAT    /    PAPER 1",gold);
    text(242,46,"From functions to observations",23,dim);
    middle(307,94,"Functions",29,activeLeft?cyan:ink,700);
    middle(895,94,"External probes",29,activeLeft?ink:lemon,700);
    for (let i=0;i<2;i++) {
      raw('<g transform="translate(49 '+(229+279*i)+') rotate(-90)">');
      middle(0,0,i?"Neural networks":"Category theory",24,i?cyan:ink,700);
      raw("</g>");
    }
    cell(left,top,w,k===8);
    cell(left,bottom,w,k===9);
    cell(right,top,W,k===11||k===12);
    const topAlpha=k===7?.64+.36*ease((p-.16)/.19)-.4*ease((p-.61)/.16):activeLeft||k===13?1:.68;
    const compact=(x,y,c,s)=>{
      dot(x,y,26,c,bg,2);eq(x,y+8,s,c,24,"middle");
    };
    function relation(x,y,model){
      compact(x,y,ink,"X");
      compact(x+292,y,ink,"Y");
      line(x+27,y,x+94,y,dim,2.5);
      arrow(x+195,y,x+262,y,dim,2.5);
      if (model) net(x+146,y,.56,cyan,.65);
      else { stroke(x+102,y-28,88,56,dim);eq(x+146,y+10,"f",ink,32,"middle"); }
    }
    // The lower curve is a piecewise linear ReLU interpolant of the same f.
    function trace(y,model,alpha) {
      group(alpha,()=>{
        const f=q=>y-50*Math.sin(q*2.31+.5)*Math.cos(.85*q);
        const x=q=>left+219+155*q;
        line(x(-1),y+47,x(1),y+47,grid,2);
        curve(q=>[x(q),f(q)],-1,1,model?dim:ink,model?2:4);
        if(model){
          const steps=[2,4,8,16,32][Math.floor(4*show(9,.40,.44))];
          for(let i=0; i<steps; i++) {
            const a=-1+2*i/steps,b=a+2/steps;
            line(x(a),f(a),x(b),f(b),cyan,3.8);
            if(steps<16) dot(x(a),f(a),3,cyan);
          }
        } else {
          const z=-1+2*show(8,.55,.34);
          dot(x(z),f(z),6,gold);
        }
      });
    }
    group(topAlpha,()=>{
      text(left+22,top+40,"A function",30,ink,"start",400,serif);
      group(exact,()=>{
        const graphTime=show(8,.48,.12);
        group(1-graphTime,()=>relation(left+73,top+119,false));
        trace(top+118,false,graphTime);
        middle(left+w/2,top+209,"Each input has an output",22,dim);
      });
      text(left+22,bottom+40,"Universal approximation",30,cyan,"start",400,serif);
      group(neural,()=>{
        const graphTime=show(9,.32,.13);
        group(1-graphTime,()=>relation(left+73,bottom+119,true));
        trace(bottom+118,true,graphTime);
        middle(left+w/2,bottom+209,"Choose weights for one function",22,ink);
      });
    });
    group(show(9,.07),()=>arrow(307,350,307,384,cyan,3));
    group(k===7?.56+.44*ease((p-.6)/.16):1,()=>{
      text(right+24,top+40,"Yoneda lemma",30,ink,"start",400,serif);
      group(yoneda,()=>{
        const fan=.42+.58*show(11,.26,.22);
        const X=760,Y=top+115;
        rect(X-35,Y-28,70,56,bg,10);
        stroke(X-35,Y-28,70,56,ink);
        eq(X,Y+10,"A",ink,31,"middle");
        for(let i=-1;i<=1;i++) {
          const y=Y+40*i;
          group(.35+.65*ease(3*fan-i-1),()=>{
            dot(618,y,6,lemon,panel,2);
            arrow(634,y,716,Y+i*15,lemon,2.7);
          });
        }
        group(fan,()=>{
          middle(655,top+205,"All probes",22,lemon);
          middle(X,top+68,"Object",20,dim);
        });
        group(show(12,.06,.23),()=>{
          arrow(811,Y,909,Y,dim,2.6);
          eq(1050,Y+9,"P ↦ Hom(P, A)",ink,29,"middle");
          middle(1027,top+205,"Up to isomorphism",23,ink,700);
        });
      });
    });
    group(1-filled,()=>{
      stroke(right,bottom,W,h,lemon,"12 11");
      text(895,535,"?",82+8*focus,lemon,"middle",400,serif);
    });
    group(focus,()=>{
      arrow(895,350,895,385,lemon,2.8);
      arrow(531,508,560,508,cyan,2.8);
    });
    group(filled,()=>{
      rect(right,bottom,W,h,panel,14);
      stroke(right,bottom,W,h,cyan);
      text(right+22,bottom+39,"Meta universal approximation",30,cyan,"start",400,serif);
      const x=722, y=478, X=1063, Y=577;
      middle(x,y,"Subject model",23,ink,700);
      middle(X,y,"Output model",23,ink,700);
      arrow(823,y-8,958,y-8,dim,2.5);
      middle(891,y-19,"request",19,dim);
      arrow(x,y+13,x,Y-30,lemon,2.7);
      middle(x,Y,"Finite probes",23,lemon,700);
      arrow(815,Y-8,956,Y-8,cyan,2.8);
      middle(X,Y,"Hypernetwork",23,green,700);
      arrow(X,Y-31,X,y+16,green,2.8);
      text(X+12,526,"weights",18,green);
    });
    const prompts=[
      "Which function? Which weights?",
      "A function specifies the output we want.",
      "A wide enough ReLU network can follow any continuous curve on this interval.",
      "What if the function is known only through observations?",
      "Each arrow into the object is a probe.",
      "Use every probe and keep track of how the arrows compose.",
      "Which finite observations suffice for the requested behavior?",
    ];
    middle(640,684,prompts[k-7],26,k===13?gold:ink,700);
    return;
  }
  if (k<=18) {
    heading("Copying and editing");
    title([
      "One weight for each side",
      "How many probes for a copy?",
      "One reading, many possible copies",
      "Keep the left side. Flatten the right.",
      "One reading, one possible edit",
    ][k-14]);
    const a=k===14?.8-.46*Math.sin(Math.PI*ease((p-.17)/.61)):.8;
    const b=k===14?.4+.51*Math.sin(Math.PI*ease((p-.48)/.5)):.4;
    const reveal=show(16,.18,.26), edit=show(17,.40,.43);
    const x=374,y=514,u=276,v=297;
    graph(x,y,u,v);
    // The subject graph stays visible as a dashed outline during the edit.
    if(edit) line(x,y,x+u,y-v*b,dim,2.4,"7 9");
    const right=mix(b,0,edit);
    group(reveal*(1-edit),()=>{
      for(const value of [.14,.27,.56,.74,.93]) {
        line(x,y,x+u,y-v*mix(b,value,reveal)*(1-edit),orange,3);
      }
    });
    if(k===18) group(.53*ease((p-.18)/.32),()=>{
      for(const value of [.14,.27,.56,.74,.93]) line(x,y,x+u,y-v*value,orange,2.4,"5 9");
    });
    line(x-u,y-v*a,x,y,cyan,5);
    line(x,y,x+u,y-v*right,edit?green:cyan,5);
    group(show(15,.24,.14),()=>{
      point(x-u,y-v*a,gold);
      eq(x-u+10,y-v*a-26,"0.8",gold,25);
    });
    group(show(15,.45,.14)*(1-reveal),()=>{
      point(x+u,y-v*b,gold);
      eq(x+u-9,y-v*b-26,"0.4",gold,25,"end");
    });
    group(edit,()=>eq(x+u-10,y-22,"0",green,26,"end"));
    if(k===14){
      column(752,253,"Left weight","a = f(−1) = "+num(a),cyan,33);
      column(752,402,"Right weight","b = f(1) = "+num(b),cyan,33);
    } else {
      label(752,235,"Probe responses",gold);
      eq(752,297,"f(−1) = 0.8",ink,35);
      group(1-reveal,()=>eq(752,355,"f(1)  = 0.4",ink,35));
      group(reveal,()=>text(752,354,"Right side unobserved",26,dim));
      line(752,388,1186,388,grid,2);
      label(752,447,k<17?"Weights for a copy":"Weights for the edit",k<17?cyan:green);
      eq(752,514,edit>.75?"(0.8, 0)":reveal>.4?"(0.8, ?)":"(0.8, 0.4)",edit>.75?green:reveal>.4?orange:cyan,42);
    }
    note([
      "f(x) = a ReLU(−x) + b ReLU(x)",
      "The two endpoint values determine the entire graph.",
      "Changing the right slope leaves the left probe unchanged.",
      "The request specifies what replaces the missing measurement.",
      "Copying needs two probes. This edit needs only one.",
    ][k-14],k===18?green:ink);
    return;
  }

  // At one input and one output coordinate, a shared prediction must lie
  // strictly inside both tolerance intervals. The full test covers all pairs.
  heading("A test before training");
  title(["Identical readings lead to identical weights",
    "Can one answer satisfy both targets?", "When the test is enough"][k-19]);
  if(k===19){
    for(let i=0;i<2;i++){
      const y=288+166*i;
      const x=196;
      line(x-94,y+39,x+94,y+39,grid,2);
      branch(x,y+39,94,105,.8,i?.2:.89,cyan,3.5);
      point(x-94,y+39-.8*105,gold);
      group(show(19,.23,.16),()=>{
        arrow(326,y,443,y,dim,2.5);
        eq(527,y+10,"0.8",gold,31,"middle");
      });
      group(show(19,.49,.19),()=>arrow(594,y,749,367+(i?18:-18),green,3));
    }
    group(show(19,.49,.19),()=>{
      net(835,367,.96,green,.55);
      middle(835,468,"Hypernetwork",24,green,700);
      middle(835,258,"Same request",22,dim);
      arrow(835,270,835,301,green,2);
    });
    group(show(19,.76,.11),()=>{
      arrow(932,367,1061,367,blue,3);
      eq(1117,379,"W",blue,42,"middle");
      middle(1117,469,"One choice",23,blue);
    });
    note("Compare the requested behaviors for every pair with the same readings.",gold);
    return;
  }
  if(k===20){
    const progress=show(20,.26,.43), d=mix(263,141,progress);
    const gap=d-193, center=640;
    middle(640,229,"At one input, compare one output coordinate.",27,dim);
    const x=center-d, X=center+d;
    if(gap<0) rect(center+gap,299,-2*gap,180,green,7,.12);
    for(const [a,y,c,s] of [[x,322,blue,"A"],[X,457,orange,"B"]]){
      line(129,y,1151,y,grid,2);
      line(a-193,y,a+193,y,c,5);
      dot(a,y,8,c);
      for(const sign of [-1,1]) dot(a+sign*193,y,7,c,bg,3);
      middle(a,y-26,"Target "+s,24,c,700);
      eq(a+(a<center?-96:96),y-17,"ε",c,28,"middle");
    }
    if(gap<0)group(ease(-gap/50),()=>{
      line(center,289,center,492,green,2.5,"6 7");
      dot(center,322,6,green);
      dot(center,457,6,green);
      middle(center,538,"One shared answer",27,green,700);
    });
    note("We need a gap below 2ε at every input, in every coordinate.",gap<0?green:ink);
    return;
  }
  label(88,238,"Every pair with the same request and probe responses",gold);
  eq(88,311,"‖T(f) − T(g)‖∞ < 2ε",ink,43);
  group(show(21,.18,.18),()=>{
    line(88,366,1180,366);
    label(88,422,"One bank of fixed features",cyan);
    eq(88,491,"x  ↦  ϕ(x)",ink,37);
    arrow(517,475,702,475,dim,3);
    label(764,422,"Generated final layer",green);
    eq(764,491,"x  ↦  W ϕ(x)",ink,37);
    middle(640,560,"Compact task space · continuous targets · dense feature span and hypernetwork class",22,dim);
  });
  note("One hypernetwork can then achieve error below ε across the family.",green);
}

if (typeof module !== "undefined") module.exports = drawIntro;
