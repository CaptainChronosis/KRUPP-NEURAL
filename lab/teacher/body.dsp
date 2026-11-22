strings=library("atlas32_strings.lib");
bars=library("atlas32_bodies.lib");
wind=library("atlas32_winds.lib");
declare name "KRUPP grounded acoustic teachers";
import("stdfaust.lib");
// Generated during compilation from the installed GRAME church-bell table
// and the roots and radial eigenfunctions of a circular clamped membrane.
tab=library("grounded-tables.lib");

x=hslider("X",0,0,1,.001);
y=hslider("Y",0,0,1,.001);
r=hslider("REC",0,0,1,.001);
memory=hslider("MEM",0,0,1,.001);
hz=hslider("Hz",220,20,4000,.01);
gate=hslider("Gate",0,0,1,.001);
impact=hslider("Impact",0,0,1,.001);
charge=hslider("Charge",0,0,1,.001);
c(i)=hslider("C%i",0,-1,1,.001);
l(i)=hslider("L%i",0,0,1,.00001); wm=l(0);ws=l(1);wb=l(2);wv=l(3);
shared=1-sum(i,27,l(i)*l(i));
sag=charge*memory;
bounded(vv)=vv/(1+abs(vv));
note=min(1600,max(60,hz));
register=hslider("RegisterCents",0,-100,100,.001); centered=note*pow(2,register/1200);
// A real impulse response of a compliant mallet on the known firmware drive.
// No random secondary mallet or unobserved pitch oscillator is introduced.
glock=library("atlas32_rotated_glockenspiel.lib");
bellBody(force,exchange)=glock.bar(force,exchange,centered,r,impact,c(0),c(1),c(2));
drum=library("atlas32_rotated_pitched_membrane.lib");
skinBody(force,exchange)=drum.membrane(force,exchange,centered,r,impact,sag,c(3),c(4),c(5));
bowed=library("atlas32_keyed_bow.lib");
bowBody(force,exchange,bowGate)=bowed.bow(force,exchange,centered,r,impact,bowGate,sag,c(6),c(7),c(8));
airtract=library("keyed_bore.lib");
oldTract(force,exchange,windGate)=airtract.throat(force,exchange,note,r,impact,windGate,sag,c(9),c(10),c(11));
// Fixed engineering headroom for hard strikes, later calibrated radiation and
// compound physical gestures. This gain never depends on the clip or branch.
links=library("atlas32_rotated_landmark_materials.lib");
vocal=library("vocal_tract.lib");
throatBody(force,exchange,windGate)=(1-voice)*oldTract(force,exchange,windGate)
    +voice*vocal.sound(force,exchange,note,r,impact,windGate,sag,c(9),c(10),c(11),x,y) with {
    distance=sqrt((1-x)*(1-x)+(1-y)*(1-y));
    t=max(0,min(1,(.345-distance)/.225));
    voice=t*t*(3-2*t);
};
process(u)=(coupled ~ _) : fi.dcblockerat(12) : *(.64) with {
  coupled(last)=pm0*bellBody(pm0*u,pm0*contact)+ps*skinBody(ps*u*2.6,ps*contact)
    +pb*bowBody(pb*u,pb*contact,pb*gate)+pt*throatBody(pt*u,pt*contact,pt*gate)
    +links.bank(u,last,centered,note,r,impact,gate,l(4),l(5),l(6),l(7),l(8),l(9),
                c(0),c(1),c(2),c(3),c(4),c(5),c(6),c(7),c(8),c(9),c(10),c(11))
    +strings.bank(u,contact,centered,r,impact,gate,l(10),l(11),l(12),l(13),l(14),l(15),
        c(0),c(1),c(2),c(3),c(4),c(5),c(6),c(7),c(8))
    +bars.bars(u,contact,centered,r,impact,l(16),l(17),c(0),c(1),c(2),c(3),c(4),c(5))
    +bars.tabla(u,contact,centered,r,impact,gate,l(18),c(3),c(4),c(5))
    +bars.upperbow(u,contact,centered,r,impact,gate,l(19),l(20),c(6),c(7),c(8))
    +wind.bank(u,contact,centered,note,r,impact,gate,l(21),l(22),l(23),l(24),l(25),l(26),c(0),c(9),c(10),c(11))
  with {
    pm0=sqrt(wm);ps=sqrt(ws);pb=sqrt(wb);pt=sqrt(wv);
    contact=shared*(.000010+.00021*r)*(bridge : fi.highpass(1,100));
    bridge=bounded(last*3) : de.fdelay(4096,min(4000,ma.SR*(.42+.21*x)/note));
  };
};