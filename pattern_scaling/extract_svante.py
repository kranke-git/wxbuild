"""Run on Svante with OMP_NUM_THREADS=1 and redirect stdout to a CSV file.
The cells are nearest to the TMY station coordinates on wxbuild's r180x90 grid.
"""
import csv, itertools, subprocess, sys, tempfile, math, concurrent.futures
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--end-year', type=int, default=2060, choices=[2060, 2100])
parser.add_argument('--seven-stations', action='store_true')
args = parser.parse_args()
end = args.end_year
start = end - 20
sites = [('Singapore__Singapore',104,1),('Helsinki__Finland',24,61),('Cairo__Egypt',32,31),('Washington__USA',282,39),('Madrid__Spain',356,41)]
if args.seven_stations:
    sites.extend([('Seattle_WA_USA',238,47), ('Boston__MA__USA',288,43)])
units = dict(tas='K',tasmax='K',tasmin='K',ps='Pa',hurs='%',clt='%',rsds='W m-2',uas='m s-1',vas='m s-1')
def extract(job):
    model,ssp,var,m=job
    p=f'/d3/pgiani/BC3/ITMDT/{model}/MONTHLY/{ssp}_Concatenated_{var}_{model}_MAVG_Amon_r180x90_M{m}.nc'
    out=subprocess.check_output(['cdo','-s','--precision','12','outputtab,date,lon,lat,value,name','-remapnn,'+grid.name,f'-selyear,{start}/{end}',p],universal_newlines=True)
    data={}
    for line in out.splitlines():
        if not line.strip() or line.startswith('#'): continue
        date,x,y,v,name=line.split()
        key=(int(date[:4]),float(x),float(y))
        if name!=var or int(date[5:7])!=m or key in data or not abs(float(v))<2e5: raise ValueError((p,line))
        data[key]=float(v)
    if len(data)!=len(sites)*(end-start+1): raise ValueError((p,len(data)))
    return [[model,ssp,loc,x,y,var,m,start,end,units[var],round(math.fsum(data[yr,x,y] for yr in range(start,end+1))/21,9)] for loc,x,y in sites]
with tempfile.NamedTemporaryFile(mode='w') as grid:
    print("gridtype = unstructured", file=grid)
    print("gridsize =", len(sites), file=grid)
    print("xvals =", *(site[1] for site in sites), file=grid)
    print("yvals =", *(site[2] for site in sites), file=grid)
    grid.flush()
    jobs=itertools.product(['CanESM5','INM-CM4-8','MPI-ESM1-2-LR'],['ssp126','ssp245','ssp370','ssp585'],units,range(1,13))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('model scenario location grid_lon grid_lat variable month start_year end_year units cmip6_mean'.split())
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for i,rows in enumerate(pool.map(extract,jobs)):
            w.writerows(rows)
            if i%108==107: print(i+1,rows[0][:2],file=sys.stderr,flush=True)

