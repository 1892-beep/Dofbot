"""측정한 카메라 자세와 독립 점으로 픽셀 광선을 물체별 파지 높이와 교차시킨다."""
import argparse
import math
from pathlib import Path
from contract import ROOT, CLASSES, CLOSE, BINS, digest, dump, read, require, family, finite_vector

def inside(p, polygon):
    x,y=p; pos=neg=False
    for a,b in zip(polygon,polygon[1:]+polygon[:1]):
        cross=(b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0])
        pos=pos or cross>1e-6;neg=neg or cross< -1e-6
    return not(pos and neg)

def polygon(poly):
    require(isinstance(poly,list) and len(poly)>=3 and all(finite_vector(p,2) for p in poly),'측정 꼭짓점 목록 필요')
    turns=[]
    for i in range(len(poly)):
        a,b,c=poly[i-2],poly[i-1],poly[i]
        turns.append((b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]))
    require(all(x>1e-5 for x in turns) or all(x< -1e-5 for x in turns),'중복·교차 없는 볼록 영역 필요')

def validate_site(site):
    require(finite_vector(site.get('observation_pose'),6) and site.get('resolution')==[640,480],'실측 관측 자세와 640×480 고정')
    require(all(0<=v<=lim for v,lim in zip(site['observation_pose'],(180,180,180,180,270,180))),'관측 자세 범위 오류')
    polygon(site['work_xy']);require(finite_vector(site.get('z_limits_mm'),2) and site['z_limits_mm'][0]<site['z_limits_mm'][1],'높이 제한 필요')
    require(finite_vector(site.get('tcp_link5_mm'),3) and site.get('tcp_measured') is True,'실물 TCP 보정 필요')
    require(set(site['bins'])==set(BINS),'좌·중·우 함 필요')
    for name,b in site['bins'].items():
        q=b['corners_xy'];polygon(q)
        require(len(q)==4 and all(inside(pt,site['work_xy']) for pt in q),'함이 작업 영역 밖')
        sides=[math.hypot(q[i][0]-q[i-1][0],q[i][1]-q[i-1][1]) for i in range(4)]
        diag=[math.hypot(q[i][0]-q[i-2][0],q[i][1]-q[i-2][1]) for i in (2,3)]
        require(all(abs(v-100)<=5 for v in sides) and all(abs(v-100*math.sqrt(2))<=7 for v in diag),'10×10cm 함 실측 필요')
        require(finite_vector([b.get('floor_z_mm')],1),'함 바닥 높이 누락')
    for i,name in enumerate(BINS):
        for other in BINS[i+1:]:
            a,b=site['bins'][name]['corners_xy'],site['bins'][other]['corners_xy']
            # 분리축 정리. 테두리를 공유하는 인접 함은 허용한다.
            axes=[(p[1]-q[1],q[0]-p[0]) for poly in (a,b) for p,q in zip(poly,poly[1:]+poly[:1])]
            def extent(poly,axis):return [sum(v*w for v,w in zip(pt,axis)) for pt in poly]
            require(any(max(extent(a,n))<=min(extent(b,n))+1e-5 or max(extent(b,n))<=min(extent(a,n))+1e-5 for n in axes),'함 영역이 겹칩니다')
    return site

def unproject(cal,pixel,z):
    import cv2,numpy as np
    uv=cv2.undistortPoints(np.array([[pixel]],dtype=float),np.asarray(cal['K']),np.asarray(cal['dist'])).ravel()
    R=np.asarray(cal['R']);t=np.asarray(cal['t']).reshape(3)
    center=-R.T.dot(t);ray=R.T.dot([uv[0],uv[1],1])
    require(abs(ray[2])>1e-8,'광선이 평면과 평행')
    k=(z-center[2])/ray[2];require(k>0,'카메라 뒤의 점')
    return (center+k*ray).tolist()

def fit(site,intrinsics):
    import cv2,numpy as np
    validate_site(site)
    fit_pts=site['fit'];held=site['held_out']
    require(len(fit_pts)>=6 and len(held)>=2,'보정 6점 이상과 독립 검사 2점 이상 필요')
    for key,dim in [('xyz_mm',3),('uv',2)]:
        vectors=[p[key] for p in fit_pts+held]
        require(all(finite_vector(v,dim) for v in vectors) and len(set(map(tuple,vectors)))==len(vectors),'중복 또는 잘못된 기준점')
    require(all(0<=p['uv'][0]<640 and 0<=p['uv'][1]<480 for p in fit_pts+held),'이미지 밖 기준점')
    fs=cv2.FileStorage(str(intrinsics),cv2.FILE_STORAGE_READ)
    try:
        require(fs.isOpened() and [int(fs.getNode(k).real()) for k in ('width','height')]==site['resolution'],'내부 보정 해상도 오류')
        K,dist=fs.getNode('K').mat(),fs.getNode('dist').mat()
    finally:fs.release()
    xyz=np.array([p['xyz_mm'] for p in fit_pts],float);uv=np.array([p['uv'] for p in fit_pts],float)
    require(np.linalg.matrix_rank(xyz-xyz.mean(0))>=2,'기준점이 한 직선 위')
    ok,rv,t=cv2.solvePnP(xyz,uv,K,dist,flags=cv2.SOLVEPNP_ITERATIVE);require(ok,'외부 보정 실패')
    R=cv2.Rodrigues(rv)[0];cal={'K':K.tolist(),'dist':dist.tolist(),'R':R.tolist(),'t':t.ravel().tolist()}
    errors=[float(np.linalg.norm(np.asarray(unproject(cal,p['uv'],p['xyz_mm'][2]))-p['xyz_mm'])) for p in held]
    limit=site['max_holdout_mm'];require(finite_vector([limit],1) and 0<limit<=10,'현장 허용 오차를 0~10mm 안에서 지정')
    require(max(errors)<=limit,'독립점 오차 초과 {} mm'.format(errors))
    return dict(site,projection=cal,holdout_errors_mm=errors,calibration_id=digest(site),intrinsics_source=str(intrinsics))

def location(site,obj):
    f=family(obj['class'],obj.get('subtype'));s=site['grasp'][f]
    require(s.get('measured') is True and finite_vector(s.get('anchor_uv_fraction'),2) and
            all(0<=v<=1 for v in s['anchor_uv_fraction']) and finite_vector([s.get('height_mm')],1),'물체별 파지점·높이 실측 필요')
    x,y,u,v=obj['box'];a,b=s['anchor_uv_fraction']
    uv=[x+a*(u-x),y+b*(v-y)]
    if 'grip_uv' in obj:
        uv=obj['grip_uv'];require(finite_vector(uv,2) and x<=uv[0]<=u and y<=uv[1]<=v,'물체 밖 접촉 지점')
    q=unproject(site['projection'],uv,s['height_mm'])
    require(inside(q[:2],site['work_xy']) and site['z_limits_mm'][0]<=q[2]<=site['z_limits_mm'][1],'작업 영역 밖 파지점')
    return q

def wrist_for(site,obj,q,base):
    f=family(obj['class'],obj.get('subtype'));s=site['grasp'][f]
    if f=='pingpong_ball' and not s.get('direction_required'):return base
    angle=obj.get('axis_deg')
    require(finite_vector([angle,s.get('axis_base_relative_deg'),s.get('tolerance_deg')],3)
            and 0<s['tolerance_deg']<=45,'파지축과 현장 기준 방향을 확인하세요.')
    x,y,u,v=obj['box'];anchor=obj.get('grip_uv') or [x+(u-x)*s['anchor_uv_fraction'][0],y+(v-y)*s['anchor_uv_fraction'][1]]
    a=math.radians(angle);b=unproject(site['projection'],[anchor[0]+12*math.cos(a),anchor[1]+12*math.sin(a)],q[2])
    relative=math.degrees(math.atan2(b[1]-q[1],b[0]-q[0])-math.atan2(q[1],q[0]))
    period=90 if f=='wood_cube' else 180
    delta=(relative-s['axis_base_relative_deg']+period/2)%period-period/2
    if abs(delta)<=s['tolerance_deg']:return base
    require(f!='paper_cup','컵 앞쪽 테두리를 J5 180°로 잡을 점을 다시 관찰하세요.')
    gain=s.get('wrist_gain');limits=s.get('validated_wrist_range')
    require(finite_vector([gain],1) and .1<=abs(gain)<=3 and finite_vector(limits,2)
            and 0<=limits[0]<=limits[1]<=270,'회전 물체용 실측 손목 보정 필요')
    options=[round(base+gain*(delta+k*period)) for k in (-1,0,1)]
    allowed=[v for v in options if limits[0]<=v<=limits[1]]
    require(allowed,'등록된 손목 범위 밖 방향');return min(allowed,key=lambda v:abs(v-base))

def drop_site(site,bin_name,label,subtype):
    b=site['bins'][bin_name];q=b['corners_xy'];spec=site['grasp'][family(label,subtype)]
    return [sum(x[i] for x in q)/4 for i in (0,1)]+[b['floor_z_mm']+spec['height_mm']-site['table_z_mm']]

def main():
    p=argparse.ArgumentParser();p.add_argument('site');p.add_argument('intrinsics');p.add_argument('out');a=p.parse_args()
    cal=fit(read(a.site),a.intrinsics);dump(a.out,cal);print('독립점 오차(mm)',cal['holdout_errors_mm'])
if __name__=='__main__':main()
