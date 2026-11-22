#ifndef KR_IRON_BODY_H
#define KR_IRON_BODY_H
/* Four finite early reflections, 3.4..26.6 ms. Equal-and-opposite stereo
   signal folds down exactly to dry. Age masks stale POOL words after Stop. */
typedef struct { float line[2048]; } KrBodyLine;
typedef struct { unsigned cursor, age, tail; } KrBodyHead;
static inline void kr_body_clear(KrBodyHead *s) { s->cursor=s->age=s->tail=0; }
static inline float kr_body_tap(const KrBodyHead *s,const KrBodyLine *line,unsigned delay)
{ return s->age<delay ? 0.f : line->line[(s->cursor-delay)&2047u]; }
static inline float kr_body_side(KrBodyHead *s,KrBodyLine *line,float dry)
{
    float wall=.12f*(kr_body_tap(s,line,149)-kr_body_tap(s,line,337))
             +.073f*(kr_body_tap(s,line,761)-kr_body_tap(s,line,1171));
    line->line[s->cursor]=dry; s->cursor=(s->cursor+1u)&2047u;
    if (s->age<2048u) ++s->age;
    if (dry!=0.f) s->tail=1171u;
    else if (s->tail) --s->tail;
    return wall;
}
#endif
