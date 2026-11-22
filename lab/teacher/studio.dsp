declare name "KRUPP close microphones and four chambers";
import("stdfaust.lib");

x=hslider("X",0,0,1,.0001);
y=hslider("Y",0,0,1,.0001);
rec=hslider("Rec",0,0,1,.0001);
room=hslider("Room",1,0,1,1);
note=hslider("Hz",220,20,6000,.01);
m(i)=hslider("M%i",0,0,1,.00001); bell=m(0);skin=m(1);bow=m(2);throat=m(3);
// Broader access to the send near the two crossing points. All inputs are
// observable by the neural instrument. No random clip-level effect selection.
pocket(cx,cy)=max(0,1-((x-cx)*(x-cx)+(y-cy)*(y-cy))/.038);
knee=.795-.14*max(pocket(.38,.38),pocket(.68,.35));
opening=max(0,(rec-knee)/(1-knee));
send=room*.32*(1-.83*bell)*opening*(2-opening);

// The direct signal remains dominant. Short parallel mic paths retain body
// transients and keep formant/plate partials recognizable at the default.
closeMic(u)=bell*metal+skin*head+bow*ribbon+throat*horn with {
    metal=.96*u+.04*(u : fi.lowpass(1,12000));
    head=.82*u+.18*(u : fi.peak_eq(2.5,135,100) :
                     co.compressor_mono(1.6,-20,.018,.095));
    ribbon=.83*u+.17*(u : ef.speakerbp(46,6900));
    horn=.83*u+.17*(u : fi.peak_eq(2.5,1380,650) : ef.speakerbp(62,9400));
};

plate=ef.piano_dispersion_filter(4,.00035,max(70,note)) : (!,_) <: _,_ :
      re.dattorro_rev(233,.86,.69,.57,.21,.54,.48,.22) :> *(.51);
stone(u)=.69*shortRoom+.31*spring with {
    shortRoom=u <: re.fdnrev0(2048,(431,673,947,1289),1,(350,2800),(.64,.42,.22),.98,0) :> *(.34);
    // The library spring includes its direct path. Take the actual spring return.
    spring=(u : re.springreverb(.16,1,.39,.16,1))-u;
};
wood=_ : fi.highpass(1,80) <: _,_ : re.kb_rom_rev1(.19,.56) :> *(.20);
tile=_ : fi.peak_eq(1.5,1750,780) <: _,_ :
     re.jpverb(.39,.37,.61,.57,.025,.41,.68,.91,.53,420,3600) :> *(.48);

process(u)=direct*dry+sqrt(wet)*returns,dry,send with {
    dry=closeMic(u);
    direct=cos(.5*ma.PI*send);
    wet=sin(.5*ma.PI*send);
    input=sqrt(wet)*dry;
    // Each chamber retains its own state as XY moves. The previous room
    // continues radiating while the next room receives the moving body.
    returns=(input*bell : plate)+(input*skin : stone)+(input*bow : wood)+(input*throat : tile);
};
