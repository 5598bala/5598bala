# Run on Windows with Python, Pillow and NumPy to regenerate bala.gif
import numpy as np, math, random
from PIL import Image,ImageDraw,ImageFont,ImageFilter
from math import sin,cos,pi
W,H=1080,320
y,x=np.mgrid[:H,:W]
r=np.hypot(x-824,y-160)
bg=np.array([5,10,26])+np.exp(-(r[:,:,None]/215)**2)*[14,30,62]+np.exp(-(((x-110)/320)**2+((y-340)/220)**2))[:,:,None]*[18,8,37]
base=Image.fromarray(bg.astype('uint8'))
d=ImageDraw.Draw(base)
random.seed(9)
for i in range(360):
 u=random.randrange(W); v=random.randrange(H)
 if u>525 or v<40 or v>285:d.point((u,v),fill=random.choice(['#39537a','#29516c','#747fa9']))
for radius in [170,207,250]:
 d.ellipse((824-radius,160-radius,824+radius,160+radius),outline='#1e3555')
for u,v in [(613,115),(986,243),(1014,52),(681,278),(515,73),(425,172)]:
 for a,b in [(0,5),(4,0)]:d.line((u-a,v-b,u+a,v+b),'#97dbff')
 d.ellipse((u-1,v-1,u+1,v+1),'white')
def label(x,y,s,f,size,c):
 d.text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/'+f+'.ttf',size),fill=c,anchor='lt')
label(71,46,'@5598bala','consola',24,'#68e9f4')
label(64,85,'Bala','segoeuib',126,'#f2f8ff')
label(72,213,'Artificial Intelligence / Machine Learning','consola',23,'#bbcbe9')
label(72,248,'Python Full Stack Developer','consola',23,'#bbcbe9')
d.rounded_rectangle((338,167,378,178),3,'#5af1dd')
t=np.linspace(0,2*pi,260,endpoint=False)
curve=np.stack([np.sin(t)+2*np.sin(2*t),np.cos(t)-2*np.cos(2*t),-np.sin(3*t)],1)
T=np.roll(curve,-1,0)-np.roll(curve,1,0)
def unit(v):return v/np.linalg.norm(v,axis=1)[:,None]
T=unit(T); N=unit(np.cross(T,[0,0,1]));B=np.cross(T,N)
a=np.arange(24)*pi/12
normal=(N[:,None,:]*np.cos(a)[None,:,None]+B[:,None,:]*np.sin(a)[None,:,None])
P=(curve[:,None,:]+.47*normal).reshape(-1,3);N=normal.reshape(-1,3)
def frame(i):
 q=i*2*pi/120
 h=.40*sin(q);k=.32*cos(q)
 R=np.array([[cos(h),0,sin(h)],[0,1,0],[-sin(h),0,cos(h)]])@np.array([[1,0,0],[0,cos(k),sin(k)],[0,-sin(k),cos(k)]])@np.array([[cos(q),sin(q),0],[-sin(q),cos(q),0],[0,0,1]])
 X,Y,Z=(P@R).T
 nx,ny,nz=(N@R).T
 s=42/(1-Z*.047)
 color=np.clip((X+Y*.65+2)/4,0,1)[:,None]
 rgb=(np.array([49,249,241])*(1-color)+color*[177,106,255])*(.23+.72*np.maximum(0,nz)-.17*ny)[:,None]+(np.maximum(0,.9*nz-.43*ny)**10)[:,None]*112
 rgb=np.clip(rgb,0,255).astype('uint8')
 layer=Image.new('RGB',(840,640))
 pen=ImageDraw.Draw(layer)
 for j in Z.argsort():
  u=round(420+2*s[j]*X[j]);v=round(320+2*s[j]*Y[j]);w=1 if nz[j]<.1 else 2
  pen.ellipse((u-w,v-w,u+w,v+w),tuple(rgb[j]))
 layer=layer.resize((420,320),Image.Resampling.LANCZOS)
 im=base.copy()
 box=(614,0,1034,320)
 im.paste(Image.fromarray(np.minimum(255,np.asarray(im.crop(box),float)+np.asarray(layer)*1.17+np.asarray(layer.filter(ImageFilter.GaussianBlur(6)))*.67).astype('uint8')),box)
 return im
palette=frame(0).quantize(256)
frames=[frame(i).quantize(palette=palette,dither=Image.Dither.NONE) for i in range(120)]
frames[0].save('bala.gif',save_all=True,append_images=frames[1:],loop=0,duration=50,optimize=False)
