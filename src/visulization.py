from src.helper import *
from src.Dijkstras import *
import matplotlib.colors as colors
from matplotlib.cm import ScalarMappable
from matplotlib.widgets import Slider
from matplotlib.lines import Line2D

def plot_disctrized_phase_space(Data,Data_0,Disctrize_box_size=10):
    Nd=Disctrize_box_size
    x=Data.copy()      
    mini = np.min(x, axis=0)        #Extract minimum value of all physical variables 
    maxi = np.max(x, axis=0)        #Extract maximum value of all physical variables
    delta=(maxi+10e-12-mini)/Nd            #Discretize the state space into cells
    idx = np.floor((x - mini) / delta).astype(int)

    grid = np.zeros((Nd, Nd))

    for i in range(len(idx)):
        d_idx = idx[i, 0]
        E_idx = idx[i, 1]
        grid[d_idx,E_idx] += 1   
    # normalize (optional)
    #grid = grid / np.max(grid)
    vmin_1, vmax_1 = np.min(grid), np.max(grid)
    norm_1 = colors.Normalize(vmin_1, vmax_1)
    tick_values_1 = np.linspace(vmin_1, vmax_1, num=5)
    sm1 = ScalarMappable(norm=norm_1, cmap='RdBu_r')

    mask=np.where(grid>0)
    grid_normalized=np.full_like(grid,0)
    grid_normalized[mask] = np.log(grid[mask])
    grid_normalized =grid_normalized/np.max(grid_normalized)
    color_map = cm.coolwarm(grid_normalized)
    print(color_map.shape)
    color="#000204"


    fig, ax = plt.subplots(dpi=500)
    it =0
    for i in range(Nd):
        for j in range(Nd):
            if grid[i, j] > 0:
                # draw cell edges
                ax.plot([j, j+1], [i, i], linewidth=1,c=color)
                ax.plot([j, j+1], [i+1, i+1], linewidth=1,c=color)
                ax.plot([j, j], [i, i+1], linewidth=1,c=color)
                ax.plot([j+1, j+1], [i, i+1], linewidth=1,c=color)
                
                ax.text(j + 0.5, i + 0.5, str(int(it)), color='blue', ha='center', va='center', fontsize=140/Nd)
                ax.scatter(j + 0.5, i + 0.5, s=1000/Nd, color=color_map[i,j], alpha=1,marker="s")
                it+=1
    #ax.plot((x[:, 1]-mini[1])/delta[1], (x[:, 0]-mini[0])/delta[0],c="black",linewidth=0.5)
    ax.plot((Data_0[:, 1]-mini[1])/delta[1], (Data_0[:, 0]-mini[0])/delta[0],c="red",linewidth=0.5)
    ax.set_xlabel("Δk",fontsize=14)
    ax.set_ylabel("Δε",fontsize=14)
    #ax.set_title(f"Partitioning of the k-ε space")
    #ax.set_facecolor("#FCFBEA")
    #fig.colorbar(sm1, ax=ax, orientation='vertical', location='right',ticks=tick_values_1)
def plot_fill_pattern(A):
    P0M=cluster_transition_matrix(A.CPT)
    #P0M=A.P
    fig_trans = plt.figure(dpi=1000)
    ax_trans = plt.gca()
    im_trans = ax_trans.imshow(P0M, cmap='Blues',norm=mcolors.LogNorm(vmin=1e-6, vmax=0.5))
    ax_trans.set_xlabel('From Box',fontsize=14)
    ax_trans.set_ylabel('To Box',fontsize=14)
    ax_trans.set_ylim(P0M.shape[0],-1)
    ax_trans.set_xlim(-1, P0M.shape[1])
    plt.show()
def plot_box_transition_matrix(CPT,k=-1,sim_time=np.inf,sample_time=1):
    Ap=cluster_transition_matrix(CPT,k,sim=sim_time,sample=sample_time)
    fig_trans = plt.figure(figsize=(10, 8),dpi=500)
    ax_trans = plt.gca()
    im_trans = ax_trans.imshow(Ap, cmap='Blues',norm=mcolors.LogNorm(vmin=1e-6, vmax=0.5))
    ax_trans.set_xlabel('From Box')
    ax_trans.set_ylabel('To Box')
    ax_trans.set_ylim(Ap.shape[0],-1)
    ax_trans.set_xlim(-1, Ap.shape[1])

    ax_trans.set_title('Box Transition Probability Matrix')
    plt.colorbar(im_trans, ax=ax_trans, label='Probability')
    plt.show()

def plot_cluster_centers(CPT,Data,k=-1,threshold=1,Path=''):
    CP=CPT[k]
    N=k
    #extremePoints, critical_points = extreme_points(Data, threshold)
    CC=cluster_centroids(CPT,Data,k=N)
    colors,c = cluster_colors(CPT,k=N)
    nclust = len(np.unique(CP))
    plt.figure(figsize=(10, 8),dpi=1000)
    plt.scatter(Data[:, 1], Data[:, 0], s=5, c=colors,alpha=0.5)
    plt.xlabel("Energy, k",fontsize=14)
    plt.ylabel("Dissipation rate, ε",fontsize=14)
    #plt.title(f"Cluster Centers, number of clusters: {nclust}")
    
    for i in range(nclust):
        #plt.scatter(CC[i,1], CC[i,0],s=100,facecolors=c[i])
        plt.text(CC[i,1], CC[i,0], str(i),
            color='black',
            ha='center',
            va='center',
            fontsize=12,
            weight='bold',
        )
    legend_elements = [
        Line2D(
            [0], [0],
            marker='o',
            color='w',
            label=f'{i}',
            markerfacecolor=c[i],
            markersize=8
        )
        for i in range(nclust)
    ]

    plt.legend(
        handles=legend_elements,
        title="Community",
        loc="best"
    )
    #plt.ylim(Data[:, 0].min() - 0.1, Data[:, 0].max() + 0.1)
    #plt.xlim(Data[:, 1].min() - 0.1, Data[:, 1].max() + 0.1)
    plt.tight_layout()
    #plt.axvline(x=critical_points[1], color='red', linestyle='--', label='Critical Point')
    #plt.axhline(y=critical_points[0], color='red', linestyle='--', label='Critical Point')
    if Path!="":
        plt.savefig(os.path.join(Path, f"Cluster_Centers_nclust={nclust}.png"))
    plt.show()

def plot_cluster_transition_matrix(CPT,method="CPT",k=-1,sim_time=np.inf,sample_time=1):
    if method=="CPT":
        N=k
        CTM=cluster_transition_matrix(CPT,k=N,sim=sim_time,sample=sample_time)
    elif method=="CTM":
        CTM=CPT
    fig_trans = plt.figure(figsize=(10, 8))
    ax_trans = plt.gca()
    im_trans = ax_trans.imshow(CTM, cmap='YlOrRd',norm=mcolors.LogNorm(vmin=1e-3, vmax=CTM.max()))
    ax_trans.set_xlabel('From Cluster')
    ax_trans.set_ylabel('To Cluster')
    ax_trans.set_title('Cluster Transition Probability Matrix')
    ax_trans.yaxis.set_major_locator(MultipleLocator(1))
    ax_trans.xaxis.set_major_locator(MultipleLocator(1))
    plt.colorbar(im_trans, ax=ax_trans, label='Probability')
    plt.show()

def plot_markov_chain(CPT,k=-1, threshold=0,type="CPT",sim_time=np.inf,sample_time=1):
    def plot_markov_chain_CTM(CTM, threshold=0):
        n = CTM.shape[0]
        G = nx.DiGraph()
        # Add nodes
        for i in range(n):
            G.add_node(i)
        # Add edges
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                p = CTM[j, i]
                if p > threshold:
                    G.add_edge(i, j, weight=p)
        # Layout
        pos = nx.spring_layout(G,k=2.0,iterations=500,seed=42)
        plt.figure(figsize=(8,8))
        # Node colors
        c = cm.tab20(np.linspace(0, 1, len(G.nodes())))
        nx.draw_networkx_nodes(
            G,
            pos,
            node_size=500,
            node_color=c
        )
        nx.draw_networkx_labels(
            G,
            pos,
            font_size=12
        )
        # Separate edge types
        double_edges = []
        single_edges = []
        for u, v in G.edges():
            # Bidirectional edge
            if G.has_edge(v, u):
                # avoid duplicates
                if u < v:
                    double_edges.append((u, v))
            else:
                single_edges.append((u, v))
        # Draw bidirectional edges
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=double_edges,
            width=2,
            arrows=True,
            arrowstyle='<|-|>',
            arrowsize=20,
            connectionstyle='arc3,rad=0.1'
        )
        # Draw single-direction edges
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=single_edges,
            width=2,
            arrows=True,
            arrowstyle='-|>',
            arrowsize=20,
            connectionstyle='arc3,rad=0.1'
        )
        plt.title("Markov Chain")
        plt.axis('off')
        plt.show()
    N  = k
    CTM = cluster_transition_matrix(CPT,k=N,sim=sim_time,sample=sample_time)
    plot_markov_chain_CTM(CTM, threshold)


def plotModeCoefficients(a, N, dt,colors="black",Path=""):
    plt.rcParams["font.family"] = "DejaVu Serif"
    t = np.linspace(1,N,N)*dt
    npoints =N
    fig1 = plt.figure(figsize=(20, 12),dpi=300)
    for i in range(9):
        match i:
            case 0:                title = "Basic Flow"
            case 1:                title = "Streaks"
            case 2:                title = "Streamwise Vortices"
            case 3:                title = "Spanwise Flow"
            case 4:                title = "Spanwise Flow"
            case 5:                title = "Normal Vertex"
            case 6:                title = "Normal Vertex"
            case 7:                title = "Fully Dimensional Mode"
            case 8:                title = "Modified Basic Flow"
        ax1 = fig1.add_subplot(3,3,i+1)
        ax1.autoscale(enable=True, axis='y', tight=True)
        if colors=="black":
            ax1.plot(t[:npoints], a[:npoints,i],c="black", linewidth=0.5)
        else:
            ax1.scatter(t[:npoints], a[:npoints,i],c=colors, linewidth=0.005)
        ax1.set_xlabel("Time", fontsize=16,fontweight='bold')
        ax1.set_ylabel(f"$a_{{{i+1}}}$", fontsize=14,fontweight='bold')
        ax1.set_title(title, fontsize=18,fontweight='bold')
        ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    if Path!="":
        plt.savefig(os.path.join(Path, f"Mode_Coefficients.png"))
    plt.show()

def plotClusterMembership(Path,CPT, npoints, dt,k=-1):
    CP=CPT[k]
    plt.rcParams["font.family"] = "DejaVu Serif"
    t = np.linspace(1,(npoints),(npoints))*dt
    fig2 = plt.figure(figsize=(12, 6))
    ax2 = fig2.add_subplot(111)
    ax2.scatter(t[:npoints], CP[:npoints], color='black', s=5)
    ax2.set_xlabel("Time", fontsize=14,fontweight='bold')
    ax2.set_ylabel("Cluster Assignment", fontsize=14,fontweight='bold')
    ax2.set_title("Cluster Membership Over Time", fontsize=16,fontweight='bold')
    ax2.yaxis.set_major_locator(MultipleLocator(1))
    ax2.grid(True, alpha=0.3)
    plt.xticks(fontweight='bold')
    plt.yticks(fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(Path, f"Cluster_Membership.png"))
    plt.show()

def plot_DE_VS_Time(DE,N,dt,colors="black",Path=""):
    plt.rcParams["font.family"] = "DejaVu Serif"
    t = np.linspace(1,N,N)*dt
    D = DE[:, 0]
    E = DE[:, 1]
    fig1 = plt.figure(figsize=(14, 12))
    npoints = N
    ax1 = fig1.add_subplot(212)
    if colors=="black":
        ax1.plot(t[:npoints], D[:npoints],c="black", linewidth=0.5)
    else:
        ax1.scatter(t[:npoints], D[:npoints],c=colors[:npoints], S=1)
    ax1.set_xlabel("t", fontsize=18,fontweight='bold')
    ax1.set_ylabel("ε", fontsize=18,fontweight='bold')
    #ax1.set_title("Dissipation Rate Over Time", fontsize=18,fontweight='bold')
    plt.xticks(fontweight='bold',fontsize=14)
    plt.yticks(fontweight='bold',fontsize=14)
    ax1.set_xlim(0,N*dt)
    ax1.grid(False)
    ax2 = fig1.add_subplot(211)
    if colors=="black":
        ax2.plot(t[:npoints], E[:npoints],c="black", linewidth=0.5)
    else:
        ax2.scatter(t[:npoints], E[:npoints],c=colors[:npoints], S=1)
    #ax2.set_xlabel("t", fontsize=18,fontweight='bold')
    ax2.set_ylabel("k", fontsize=18,fontweight='bold')
    #ax2.set_title("Energy Over Time", fontsize=18,fontweight='bold')
    ax2.grid(False)
    ax2.set_xlim(0,N*dt)
    plt.xticks(fontweight='bold',fontsize=14)
    plt.yticks(fontweight='bold',fontsize=14)
    plt.tight_layout()
    #plt.savefig(os.path.join(Path, f"Dissipation_Energy.png"))
    plt.show()

def plot_dijkstra_shortest_path(A,data, start, end,k=-1,sim_time=np.inf,sample_time=1):
    
    spp=dijkstra_shortest_path(A,start,end,cluster=k,sim=sim_time,sample=sample_time)
    spp=list(spp[0])
    #print(spp)
    CC=cluster_centroids(CPT,data)
    colors,ci = cluster_colors(CPT)
    nclust = len(np.unique(CPT[k]))
    plt.figure(figsize=(12, 8))
    for i in spp:
        plt.scatter(
            data[CPT[k] == i, 1],
            data[CPT[k] == i, 0],
            s=5,
            color=ci[i],
        )

    for i in range(nclust):
        if np.isin(i,spp): 
            continue
        plt.scatter(
        data[CPT[k] == i, 1],
        data[CPT[k] == i, 0],
        s=5,
        color="lightgray",
        )

    for i in spp:
        plt.scatter(CC[i,1], CC[i,0],s=200,facecolors="red")
        plt.text(CC[i,1], CC[i,0], str(i),
            color='white',
            ha='center',
            va='center',
            fontsize=8,
            weight='bold',
        )
    #plt.xlim(0.1,0.2)
    #plt.ylim(0.3,1)
    plt.xlabel("Energy")
    plt.ylabel("Dissipation")
    plt.title(f"Dijkstra's shortest path from cluster {start} to cluster {end}")
    #plt.savefig(os.path.join(Case, f"Dijkstra_shortest_path_{start}_to_{end}.png"))
    plt.show()
def plot_dijkstra_discretized_shortest_path(A,Data,source,target,Disctrize_box_size=50,sim_time=np.inf,sample_time=1):

    path,prob =dijkstra_shortest_path(A,source,target,sim=sim_time,sample=sample_time)

    Nd=Disctrize_box_size
    x=Data.copy()      
    mini = np.min(x, axis=0)        #Extract minimum value of all physical variables 
    maxi = np.max(x, axis=0)        #Extract maximum value of all physical variables
    delta=(maxi+10e-12-mini)/Nd            #Discretize the state space into cells
    idx = np.floor((x - mini) / delta).astype(int)

    grid = np.zeros((Nd, Nd))

    for i in range(len(idx)):
        d_idx = idx[i, 0]
        E_idx = idx[i, 1]
        grid[d_idx,E_idx] += 1 
    color="#000204"
    fig, ax = plt.subplots(figsize=(8, 8),dpi=500)
    
    it =0
    for i in range(Nd):
        for j in range(Nd):
            if grid[i, j] > 0:
                # draw cell edges
                ax.plot([j, j+1], [i, i], linewidth=1,c=color)
                ax.plot([j, j+1], [i+1, i+1], linewidth=1,c=color)
                ax.plot([j, j], [i, i+1], linewidth=1,c=color)
                ax.plot([j+1, j+1], [i, i+1], linewidth=1,c=color)
                #ax.text(j + 0.5, i + 0.5, str(int(it)), color='black', ha='center', va='center', fontsize=140/Nd)
                it+=1
    c  = ["green"]
    for i in range(len(path)-2):
        c.append("lightblue")
    c.append("red")
    for box in path:
        it=0
        for i in range(Nd):
            for j in range(Nd):
                if grid[i, j] > 0:
                    if it==box:
                        ax.scatter(j + 0.5, i + 0.5, s=1500/(Nd), color=c[path.index(box)], alpha=1,marker="s")
                        
                    it+=1
    ax.set_xlabel("Δk",fontsize=14)
    ax.set_ylabel("Δε",fontsize=14)
    #ax.plot((Data[:, 1]-mini[1])/delta[1], (Data[:, 0]-mini[0])/delta[0],c="black",zorder=1,linewidth=0.3)
def plot_cluster_distance_matrix(Path,CPT, Data,k=-1):
    CP=CPT[k]
    N=k
    CC=cluster_centroids(CPT,Data,k=N)
    nclust = len(np.unique(CP))
    DS=np.zeros((nclust, nclust))
    for i in range(nclust):
        for j in range(nclust):
            DS[i, j] = np.linalg.norm(CC[i] - CC[j])
    fig4 = plt.figure(figsize=(8, 6))
    ax = plt.gca()
    im = ax.imshow(DS, cmap='coolwarm')
    # Force integer tick positions
    ax.set_xticks(np.arange(nclust))
    ax.set_yticks(np.arange(nclust))
    # Optional: label them as integers
    ax.set_xticklabels(np.arange(nclust))
    ax.set_yticklabels(np.arange(nclust))
    plt.colorbar(im, ax=ax, label='Distance')
    plt.title('Distance Matrix Between Clusters')
    plt.xlabel('Cluster')
    plt.ylabel('Cluster')
    plt.savefig(os.path.join(Path, f"Distance_Matrix_Clusters.png"))
    plt.show()
def plot_eigenvectors(Data,P,eigen_value,discretization_box_size):
    eigen_values, eigen_vectors = eig(P)
    idx = np.argsort(abs(eigen_values))[::-1]
    eigen_values_sorted = np.array(eigen_values)[idx]
    eigen_vectors_sorted = np.array(eigen_vectors)[:, idx]

    Nd=discretization_box_size
    x=Data.copy()      
    mini = np.min(x, axis=0)        #Extract minimum value of all physical variables 
    maxi = np.max(x, axis=0)        #Extract maximum value of all physical variables
    delta=(maxi+10e-12-mini)/Nd            #Discretize the state space into cells
    idx = np.floor((x - mini) / delta).astype(int)
    grid = np.zeros((Nd, Nd))

    for i in range(len(idx)):
        d_idx = idx[i, 0]
        E_idx = idx[i, 1]
        grid[d_idx,E_idx] += 1
        
    grid_eigen_vector_values = np.zeros((len(eigen_values_sorted), Nd, Nd))
    grid_log_eigen_vector_values = np.ones((len(eigen_values_sorted), Nd, Nd))*np.inf

    for k in range(len(eigen_values_sorted)):
        it = 0
        for i in range(Nd):
            for j in range(Nd):
                if grid[i, j] > 0:
                    grid_eigen_vector_values[k, i, j] = np.abs(eigen_vectors_sorted[it, k])
                    if grid_eigen_vector_values[k, i, j]> 0:
                        grid_log_eigen_vector_values[k, i, j] = np.log(grid_eigen_vector_values[k, i, j])  
                    it += 1
    #Plot
    plt.close('all')
    fig, ax = plt.subplots()
    color="#000204"
    for i in range(Nd):
        for j in range(Nd):
            if grid[i, j] > 0:
                # draw cell edges
                ax.plot([j, j+1], [i, i], linewidth=0.1,c=color)
                ax.plot([j, j+1], [i+1, i+1], linewidth=0.1,c=color)
                ax.plot([j, j], [i, i+1], linewidth=0.1,c=color)
                ax.plot([j+1, j+1], [i, i+1], linewidth=0.1,c=color)
                
    #color bar
    data = grid_log_eigen_vector_values[eigen_value]
    mask = data!=0
    vmin_1 = np.min(data[mask])
    vmax_1 = np.max(data[mask])
    norm_1 = colors.Normalize(vmin_1, vmax_1)
    cbar = fig.colorbar(ScalarMappable(norm=norm_1, cmap='Blues'), ax=ax)
    ax.set_title(f"Eigenvalue: {abs(eigen_values_sorted[eigen_value]):.4f}")

    plt.subplots_adjust(left=0.15)
    slider_ax = plt.axes([0, 0.2, 0.03, 0.6])
    slider = Slider(
        slider_ax,
        'Eigenvalue',
        0,
        len(eigen_values_sorted) - 1,
        valinit=0,
        valstep=1,
        orientation='vertical'
    )
    color_map = np.zeros((Nd, Nd, 4))
    im = ax.imshow(
        grid_log_eigen_vector_values[eigen_value],
        cmap='Blues',
        origin='lower',
        extent=[0, Nd, 0, Nd]
    )
    def update(val):
        a = int(slider.val)
        data = grid_log_eigen_vector_values[a]
        mask = data<0
        vmin_1 = np.min(data[mask])
        vmax_1 = np.max(data[mask])
        norm_1 = colors.Normalize(vmin_1, vmax_1)


        im.set_data(data)
        im.set_norm(norm_1)
        cbar.update_normal(im)
        ax.set_xlabel("Δk",fontsize=14)
        ax.set_ylabel("Δε",fontsize=14)
        ax.set_title(f"Eigenvalue, λ: {abs(eigen_values_sorted[a]):.4f}")
        fig.canvas.draw_idle()
    slider.on_changed(update)
    plt.show()


def plot_cycles_period(Cycles,Data,Disctrize_box_size=50,period=2):
    
    cycles_period=[]
    for i,cycle in enumerate(Cycles):
        if len(cycle[0])==period :#and len(cycles_period)<1:
            cycles_period.append(cycle)
            print(cycle)
    #cycles_period=heapq.nlargest(50, cycles_period, key=lambda x: x[1])
    #print(min(cycles_period,key =lambda x:x[1])[1])
    Nd=Disctrize_box_size
    x=Data.copy()      
    mini = np.min(x, axis=0)        #Extract minimum value of all physical variables 
    maxi = np.max(x, axis=0)        #Extract maximum value of all physical variables
    delta=(maxi+10e-12-mini)/Nd            #Discretize the state space into cells
    idx = np.floor((x - mini) / delta).astype(int)

    grid = np.zeros((Nd, Nd))

    for i in range(len(idx)):
        d_idx = idx[i, 0]
        E_idx = idx[i, 1]
        grid[d_idx,E_idx] += 1 


    color="#000204"
    fig, ax = plt.subplots(figsize=(8, 8),dpi=300)
    it =0
    for i in range(Nd):
        for j in range(Nd):
            if grid[i, j] > 0:
                # draw cell edges
                ax.plot([j, j+1], [i, i], linewidth=1,c=color)
                ax.plot([j, j+1], [i+1, i+1], linewidth=1,c=color)
                ax.plot([j, j], [i, i+1], linewidth=1,c=color)
                ax.plot([j+1, j+1], [i, i+1], linewidth=1,c=color)
                
                ax.text(j + 0.5, i + 0.5, str(int(it)), color='black', ha='center', va='center', fontsize=140/Nd)
                it+=1
    c  = cm.tab20(np.linspace(0, 1, len(cycles_period)))

    for cycle,prob in cycles_period:
        #print(cycle)
        for box in cycle:
            it=0
            for i in range(Nd):
                for j in range(Nd):
                    if grid[i, j] > 0:
                        if it==box:
                            ax.scatter(j + 0.5, i + 0.5, s=1500/(Nd), color=c[cycles_period.index((cycle,prob))], alpha=1,marker="s")
                            

                        it+=1
    ax.set_xlabel("Δk",fontsize=14)
    ax.set_ylabel("Δε",fontsize=14)