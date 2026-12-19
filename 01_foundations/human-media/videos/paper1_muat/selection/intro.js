// Each probe records two hidden activations. A linear map selects
// one coordinate from each vector to form the output layer.
function probeExample() {
  const hidden=x=>[Math.max(0,-.8*x),Math.max(0,.4*x)];
  const weights=[hidden(-1)[0],hidden(1)[1]];
  const subject=x=>hidden(x).reduce((a,b)=>a+b);
  const output=x=>weights[0]*Math.max(0,-x)+weights[1]*Math.max(0,x);
  return {hidden, weights, subject, output};
}

/* The first section is time-based, so scrubbing and offline rendering agree.
   The two-branch example is f(x) = a max(-x,0) + b max(x,0) on [-1,1]. */
function drawIntro(cue, progress, g, edit=false) {
  // Leave the fourth cell open for the identity argument. The following
  // three lines retrace the same path in both cells with a shared clock.
  const path = cue>=12 && cue<=15 ? [0,.33,.62,.86,1] :
    cue>=16 && cue<=18 ? [0,.41,.86,1] : null;
  const step = cue < 16 ? cue-12 : cue-16;
  const k = cue<12 ? cue : cue<=15 ? 12 : cue<=18 ? 13 : cue-5;
  const p = path ? g.mix(path[step],path[step+1],progress) : progress;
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
  if (k<=6) {
    // Relative phrase positions follow the spoken opening, without edit padding.
    const model=probeExample();
    const pulse=(x,y,X,Y,t,c=gold)=>{
      if(t>0 && t<1) point(mix(x,X,t),mix(y,Y,t),c);
    };
    const vector=v=>"["+v.join(", ")+"]";
    const fmt=x=>String(x).replace("-", "−");
    if(k===1) {
      label(68,72,"MUAT    /    PAPER 1",gold);
      text(65,244,"How many probes",66,ink,"start",400,serif);
      text(65,325,"for an exact copy?",66,cyan,"start",400,serif);
      line(70,380,155,380,cyan,4);
      const x=931, y=490, w=232, h=307;
      graph(x,y,w,h);
      const X=z=>x+w*z, Y=z=>y-h*model.subject(z);
      branch(x,y,w,h,...model.weights,cyan,8);
      const sweep=show(1,.56,.38), z=2*sweep-1;
      group(show(1,.04,.13),()=>{
        line(73,441,120,441,cyan,6);
        text(139,450,"Subject model",28,cyan, "start",700);
      });
      group(show(1,.51,.12),()=>{
        line(73,495,120,495,blue,5,"9 7");
        text(139,504,"Output model",28,blue,"start",700);
      });
      // A dark separator keeps the two coincident curves distinguishable.
      if(sweep>0) {
        const overlay=(a,b)=>{
          line(X(a),Y(a),X(b),Y(b),bg,6);
          line(X(a),Y(a),X(b),Y(b),blue,4,"10 7");
        };
        overlay(-1,Math.min(z,0));
        if(z>0) overlay(0,z);
        if(sweep<1) {
          line(X(z),y,X(z),Y(z),gold,2,"5 6");
          point(X(z),Y(z),gold);
        }
      }
      for(const q of [-1,1]) group(show(1,q<0?.14:.32,.12),()=>point(X(q),Y(q),gold));
      line(68,602,1210,602,grid);
      text(69,657,"From Observations to Weights",28,ink,"start",400,serif);
      return;
    }
    if(k===2) {
      heading("Comparable probes");
      title("Can we work across modalities and architectures?");
      const signal=show(2,.06,.30);
      for(const [i,y] of [275,432].entries()) {
        const c=i?blue:cyan;
        if(!i) text(145,y+10,"“blue”",43,ink,"middle",400,serif);
        else {
          for(let j=0;j<=34;j++){
            const u=j/34, a=Math.sin(Math.PI*u);
            const v=3+32*a*a*(.22+.78*Math.abs(Math.sin(j*1.23)*Math.cos(j*.14)));
            line(78+j*4,y-v,78+j*4,y+v,u<=signal?gold:dim,3);
          }
          middle(146,y+65,"“blue”",23,dim);
        }
        arrow(241,y,310,y,dim,2.5);
        pulse(241,y,310,y,signal);
        // A dense network and a stack of filters use the same two score axes.
        if(!i) net(403,y,.92,c,.55);
        else for(let j=0;j<3;j++){
          const x=340+j*43;
          rect(x,y-43,32,86,panel,6);
          for(let u=0;u<6;u++) line(x+6,y-32+13*u,x+12+13*Math.abs(Math.sin(u+2*j)),y-32+13*u,c,4);
        }
        middle(403,y+85,i?"Audio model":"Text model",23,c,700);
        arrow(496,y,559,y,dim,2.5);
        const x=594, base=y+48;
        line(x,base-99,x,base,dim,2.5);
        line(x,base,x+123,base,dim,2.5);
        middle(x+65,base+28,"“blue”",21,dim);
        text(x-10,base-76,"“red”",20,dim,"end");
        const u=x+120*(i?.8:.9), v=base-95*(i?.2:.1);
        group(show(2,.30,.16),()=>{
          line(u,base,u,v,c,2,"3 4");
          line(x,v,u,v,c,2,"3 4");
          point(u,v,c);
        });
      }
      middle(652,201,"Score for “blue”",23,ink,700);
      line(792,197,792,537,grid);
      for(const [i,name] of ["Fingerprint","Merge","Edit"].entries()){
        const y=252+i*106, on=show(2,[.38,.51,.64][i],.09);
        const color=[cyan,green,gold][i];
        const c=on>.5?color:dim;
        if(i===0) for(let j=0;j<5;j++) {
          const h=[10,21,14,18,7][j];
          line(854+j*10,y-h,854+j*10,y+h,c,5);
        } else if(i===1) {
          for(const sign of [-1,1]) line(850,y+sign*19,876,y,sign<0?cyan:blue,3);
          arrow(876,y,904,y,c,3);
        } else {
          line(850,y+15,876,y-12,c,3);
          line(876,y-12,906,y+13,grid,3,"5 5");
          line(876,y-12,906,y-12,c,3);
          dot(906,y-12,5,c);
        }
        text(937,y+9,name,32,c,"start",700);
        if(i===1) text(938,y+40,"Blend behaviors",21,dim);
        group(on,()=>line(828,y-26,828,y+26,color,4));
      }
      note("The readings must be comparable. These scores are illustrative.",gold);
      return;
    }
    if(k===3 || k===4) {
      heading("From probes to weights");
      title(k===3?"Look inside the subject model":"From hidden activations to new weights");
      const first=show(3,.32,.13), second=show(3,.59,.12);
      const reveal=[show(3,.45,.13),show(3,.71,.14)];
      const x=211, y=355;
      middle(x,212,"Subject model",28,cyan,700);
      rect(75,235,272,240,panel,16);
      stroke(75,235,272,240,cyan);
      const probe=second>0?1:-1;
      const active=k===3 && first>0 && p<.94;
      for(const [j,sign] of [-1,1].entries()){
        const Y=y+sign*72;
        const lit=active && probe===sign;
        line(121,y,x,Y,lit?cyan:grid,4);
        line(x,Y,305,y,lit?cyan:grid,4);
        dot(x,Y,22,cyan,lit?cyan:panel,3);
        middle(x,Y+7,j?"h₂":"h₁",21,lit?bg:ink,700);
        // Both taps leave the hidden layer. The sum at the right is never sampled.
        const tap=show(3,.40,.12);
        group(tap,()=>{
          line(x+23,Y,365,Y,gold,2.7);
          line(365,Y,365,y,gold,2.7);
          dot(365,Y,4,gold);
          arrow(365,Y,393,Y,gold,2.7);
          for(const t of reveal) pulse(x+28,Y,376,Y,t);
        });
        if(k===3) for(const t of [first,second]) pulse(151,y+sign*22,x-24,Y-sign*19,t,cyan);
      }
      dot(119,y,24,cyan,bg,2.5);
      middle(119,y+8,active?(probe<0?"−1":"+1"):"x",23,gold,700);
      dot(305,y,22,cyan,bg,2.5);
      middle(305,y+8,"+",28,ink);
      middle(211,521,"f(x) = h₁ + h₂",26,cyan);
      group(show(3,.32,.14),()=>middle(502,212,"Hidden activations",25,gold,700));
      for(const [j,q] of [-1,1].entries()){
        const Y=y+q*72;
        group(j?second:first,()=>middle(502,Y-27,"x = "+(q<0?"−1":"+1"),23,dim));
        group(reveal[j],()=>{
          middle(502,Y+12,vector(model.hidden(q)),35,gold,700);
          if(k===4) {
            const send=show(4,.33+.05*j,.16);
            group(show(4,.31,.10),()=>arrow(620,Y,707,y+q*34,gold,2.7));
            pulse(620,Y,707,y+q*34,send);
          }
        });
      }
      if(k===3) {
        line(681,203,681,518,grid);
        middle(950,213,"Two hidden units",28,cyan,700);
        eq(946,294,"h₁ = ReLU(−0.8x)",cyan,33,"middle");
        eq(946,386,"h₂ = ReLU(0.4x)",cyan,33,"middle");
        group(show(3,.72,.17),()=>{
          line(759,432,1136,432,grid);
          middle(946,487,"Record both before adding.",26,ink);
        });
        note("Each probe gives a vector of two activations.");
      } else {
        const gen=show(4,.53,.18);
        group(show(4,.33,.13),()=>{
          net(795,y,.96,green,.55+.45*gen);
          middle(795,212,"Hypernetwork",26,green,700);
        });
        group(show(4,.49,.13),()=>{
          arrow(881,y,1032,y,green,3.5);
          middle(958,317,"Weights",23,green,700);
          pulse(889,y,1024,y,gen,green);
        });
        group(show(4,.59,.13),()=>middle(957,402,vector(model.weights),25,green,700));
        group(show(4,.66,.14),()=>{
          rect(1048,y-75,144,150,panel,14);
          stroke(1048,y-75,144,150,blue);
          for(const side of [-1,1]) {
            const Y=y+side*43;
            line(1072,y,1120,Y,blue,2.6);
            line(1120,Y,1168,y,green,side<0?5:2.5);
            dot(1120,Y,10,blue,panel,3);
          }
          for(const X of [1072,1168]) dot(X,y,10,blue,panel,3);
          middle(1120,212,"Output model",26,blue,700);
          middle(1032,490,"Fixed features",22,dim);
          middle(1032,530,"[ReLU(−x), ReLU(x)]",28,blue,700);
        });
        note("Illustrative construction  ·  The generated weights combine two fixed features.");
      }
      return;
    }
    if(k===5) {
      heading("Testing the reconstruction");
      title("Do they match on a new input?");
      const q=-.5, travel=show(5,.49,.29), read=show(5,.78,.12);
      const y=488,w=184,h=228;
      group(show(5,.36,.13),()=>{
        middle(640,275,"New input",24,dim,700);
        middle(640,331,"x = "+fmt(q),35,gold,700);
      });
      for(const [i,x] of [296,984].entries()) {
        const c=i?blue:cyan, value=(i?model.output:model.subject)(q);
        middle(x,213,i?"Output model":"Subject model",30,c,700);
        graph(x,y,w,h);
        branch(x,y,w,h,...model.weights,c,5);
        const X=x+w*q, Y=y-h*value;
        // Identical values travel together and land on the two graphs.
        pulse(640+(i?1:-1)*86,324,X,Y,travel);
        group(read,()=>{
          line(X,y,X,Y,gold,2.5,"6 6");
          point(X,Y,gold);
          text(X+20,Y-23,fmt(value),37,c,"start",700);
        });
      }
      group(read,()=>middle(640,427,"=",62,green,700));
      note("This input lies between the two probes.",gold);
      return;
    }
    heading("From observations to weights");
    title("A Meta Universal Approximation Theorem");
    middle(640,227,"When can a fingerprint determine weights?",34,ink,700);
    const generate=show(6,.33,.23), match=show(6,.54,.36);
    for (let i=0;i<2;i++){
      const x=i?921:346;
      group(.35+.65*(i?match:generate),()=>{
        if(!i) {
          for(let j=0;j<5;j++){
            const h=[16,37,25,31,12][j];
            line(171+j*13,380-h,171+j*13,380+h,gold,6);
          }
          arrow(244,380,333,380,green,3);
          pulse(246,380,328,380,generate,green);
          net(434,380,1.1,green,.8);
        } else {
          const h=153, y=451;
          line(x-169,y,x+169,y,grid);
          line(x,y-h,x,y,grid);
          branch(x,y,147,h,.8,.4,cyan,6);
          const gap=mix(.38,.035,match);
          for(const q of [-1,1]) line(x,y-h*gap,x+q*147,y-h*((q<0?.8:.4)+gap),blue,4,"8 7");
        }
        middle(x,539,i?"Arbitrary accuracy":"Continuous weight generation",31,i?blue:green,700);
      });
    }
    line(640,300,640,550,grid);
    note("How close can the output behavior get across the whole family?",gold);
    return;
  }
  // Figure 1. The direct and probe routes share endpoints in both rows.
  if (k<=13) {
    const left=82, right=465, top=99, bottom=395, w=355, W=779, h=255;
    const reveal=edit?1:show(13,.015,.09);
    label(55,39,"MUAT    /    PAPER 1",gold);
    text(255,39,edit?"§ 10     Change the request":"§ 1     Figure 1.  Functions and external probes",23,dim);
    middle(left+w/2,81,"Functions",28,k<=10?cyan:ink,700);
    middle(right+W/2,81,"External probes",28,k>10?lemon:ink,700);
    const cell=(x,y,width,c=grid)=>{
      rect(x,y,width,h,panel,14);
      stroke(x,y,width,h,c);
    };
    const math=(x,y,s,size,c=ink)=>text(x,y,s,size,c,"middle",400,serif);
    for (const y of [top,bottom]) {
      const neural=y===bottom;
      raw('<g transform="translate(49 '+(y+h/2)+') rotate(-90)">');
      middle(0,0,neural?"Neural networks":"Category theory",24,neural?cyan:ink,700);
      raw("</g>");
      cell(left,y,w,k===(neural?9:8)?cyan:grid);
    }
    cell(right,top,W,k===11||k===12?lemon:grid);

    // As the approximation improves, the lower graph follows the same curve.
    // Restore the arrows when we move to the right column.
    function functions(y,model) {
      const x=left+w/2, Y=y+132;
      text(left+19,y+38,model?"Universal approximation":"A function",29,model?cyan:ink,"start",400,serif);
      const tracing=(model?show(9,.31,.12):show(8,.47,.12))*(1-show(10,.05,.16));
      group(1-tracing,()=>{
        for (const sign of [-1,1]) {
          const X=x+sign*128;
          dot(X,Y,25,ink,bg,2);
          math(X,Y+9,sign<0?(model?"I":"X"):(model?"ℝ":"Y"),28);
          middle(X,Y+57,sign<0?"Input":"Output",20,dim);
        }
        line(x-102,Y,x-44,Y,dim,2.5);
        arrow(x+44,Y,x+100,Y,dim,2.5);
        if(model) net(x,Y,.56,cyan,.65);
        else { stroke(x-42,Y-28,84,56,dim);math(x,Y+9,"f",32); }
        middle(x,Y+57,model?"Network":"Rule",20,dim);
      });
      group(tracing,()=>{
        const f=q=>Y-49*Math.sin(q*2.31+.5)*Math.cos(.85*q);
        const X=q=>x+146*q;
        line(X(-1),Y+47,X(1),Y+47,grid,2);
        curve(q=>[X(q),f(q)],-1,1,model?dim:ink,model?2:4);
        if(model){
          const steps=[2,4,8,16,32][Math.floor(4*show(9,.40,.44))];
          for(let i=0;i<steps;i++){
            const a=-1+2*i/steps,b=a+2/steps;
            line(X(a),f(a),X(b),f(b),cyan,3.8);
            if(steps<16) dot(X(a),f(a),3,cyan);
          }
        } else {
          const z=-1+2*show(8,.55,.34);
          dot(X(z),f(z),6,gold);
        }
      });
      middle(x,y+232,model?"Choose weights for one function":"Each input has an output",21,model?cyan:ink);
    }
    group(k>=11?.78:1,()=>{
      functions(top,false);
      functions(bottom,true);
      group(show(9,.07),()=>{
        arrow(166,top+h+5,166,bottom-6,cyan,2.5);
        text(183,381,"Approximate f",20,cyan);
      });
    });

    // One clock drives both diagrams. In the lower row the final arrow
    // supplies weights. The approximation is in behavior, not in weight space.
    function square(y,model) {
      const x=661, X=1063, a=y+98, b=y+193;
      const c=model?cyan:ink;
      const box=(cx,cy,width,s,size,color=ink)=>{
        rect(cx-width/2,cy-24,width,48,bg,14);
        stroke(cx-width/2,cy-24,width,48,color);
        math(cx,cy+9,s,size,color);
      };
      text(right+20,y+35,model?"Meta universal approximation":"Yoneda lemma",29,c,"start",400,serif);
      if(model) text(right+W-20,y+34,"Two-probe example",21,dim,"end");
      else raw('<text x="1224" y="'+(y+34)+'" fill="'+dim+'" font-family="'+serif+
        '" font-size="22" text-anchor="end">F : C<tspan dy="-8" font-size="15">op</tspan><tspan dy="8"> → Set</tspan></text>');
      middle(x,y+64,model?"Subject model":"Object",20,c,700);
      if(model) net(x,a,.48,cyan,.8,true);
      else box(x,a,74,"A",29);
      const fan=model?[-1,1]:[-1,0,1];
      middle(535,y+64,model?"Two probes":"All probes",19,lemon);
      fan.forEach((s,i)=>group(model?1:.4+.6*show(11,.18+i*.14,.16),()=>{
        arrow(488,a+21*s,x-44,a+10*s,lemon,2.5);
      }));
      if(model) eq(538,a+52,"p₁, p₂",dim,21,"middle");
      else math(538,a+52,"g : P → A",22,dim);
      group(model?1:show(12,.02,.14),()=>{
        middle(X,y+64,model?"Output model":"Value at A",20,c,700);
        if(model) net(X,a,.48,blue,.95);
        else box(X,a,108,"F(A)",29);
        const end=X-(model?45:62);
        line(x+44,a,end,a,c,2.3,"8 9");
        for(const s of [-1,1]) line(end-11,a+6*s,end,a,c,2.3);
        middle(852,a-13,model?(edit?(progress<.38?"Copy    (u, v)":"Edit    (q, v)"):"Target behavior  T(f)"):"A  ↦  F(A)",22,c);
        group(model?1:show(12,.32,.10),()=>{
          arrow(x,a+30,x,b-30,lemon,2.7);
          text(x+16,a+55,model?"Responses":"Probe views",20,lemon);
          box(x,b,110,model?"S(f)":"yA",28,lemon);
          const dest=X-(model?49:85);
          arrow(x+62,b,dest,b,c,2.6);
          middle(857,b+30,model?(edit && progress>.58?"v alone":"f(p₁),  f(p₂)"):"Consistent assignments",21,c);
          if(model){
            net(X,b,.54,green,.93);
            middle(X,b+51,"Hypernetwork",20,green,700);
            arrow(1210,b,X+50,b,green,2.6);
            middle(1167,b-12,"Request q",19,green);
          } else box(X,b,156,"Nat(yA, F)",25);
          group(model?1:show(12,.62,.10),()=>{
            arrow(X,b-(model?36:29),X,a+31,model?green:c,2.7);
            if(model) text(X-51,a+55,"Weights",19,green,"end",700);
            eq(X-29,a+56,model?"≈":"≅",c,28,"middle");
            text(X+15,a+55,model?"Within ε":"Exact match",20,c,"start",700);
          });
        });
        const pulse=(lo,hi,x1,y1,x2,y2,color)=>{
          const t=(p-lo)/(hi-lo);
          if(t>0 && t<1) group(Math.min(1,t*7,(1-t)*7),()=>{
            point(mix(x1,x2,t),mix(y1,y2,t),color);
          });
        };
        if (k<12) return;
        pulse(.14,.32,x+47,a,X-66,a,gold);
        pulse(.39,.49,x,a+29,x,b-30,lemon);
        pulse(.49,.67,x+62,b,X-85,b,lemon);
        pulse(.67,.83,X,b-36,X,a+31,model?green:lemon);
      });
    }
    group(k<11?.40:edit?.50:1,()=>square(top,false));
    // At the identity, the assignment gives the original value back.
    // Keep the probe fan in sight and draw attention to the return arrow.
    if(cue===14 || cue===15) {
      const glow=cue===14?show(12,.62,.08):1-ease(progress/.4);
      group(glow,()=>{
        rect(482,top+123,119,41,panel,4);
        math(541,top+152,"id : A → A",22,lemon);
        arrow(488,top+98,617,top+98,lemon,4);
        arrow(1063,top+164,1063,top+129,lemon,4);
      });
    }
    group(1-reveal,()=>{
      stroke(right,bottom,W,h,lemon,"12 11");
      math(right+W/2,bottom+160,"?",88,lemon);
    });
    group(reveal,()=>{
      arrow(716,top+h+5,716,bottom-6,cyan,2.5);
      text(733,381,"Finite-probe analogue",20,cyan);
      cell(right,bottom,W,cyan);
      square(bottom,true);
    });
    const prompts=[
      "Which function? Which weights?",
      "A function specifies the output we want.",
      "A wide enough ReLU network can follow any continuous curve on this interval.",
      "What if the function is known only through observations?",
      "Each arrow into the object is a probe.",
      "One value gives an answer to every probe.",
      "A probe gives the same answer whether we take one step or two.",
      "The identity probe gives the original value back.",
      "What would close the loop in the fourth corner?",
      "The dashed arrow specifies the behavior we want.",
      "Read the subject. Generate weights. Run the output model.",
      "The two routes agree exactly above. How close can they get below?",
    ];
    middle(640,694,edit?"Which reading does the request replace?":prompts[cue-7],25,cue>=15?gold:ink,700);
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
    middle(640,560,"Compact tasks · continuous readings and targets · dense feature span and hypernetwork class",22,dim);
  });
  note("One hypernetwork can then achieve error below ε across the family.",green);
}

if (typeof module !== "undefined") {
  module.exports = drawIntro;
  module.exports.probeExample = probeExample;
}
