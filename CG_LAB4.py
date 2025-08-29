import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
import math

class Projection3D:
    """
    A class to demonstrate orthogonal and perspective projections
    of 3D objects onto a 2D plane.
    """
    
    def __init__(self):
        """Initialize the 3D cube vertices and edges."""
        # Define vertices of a unit cube centered at origin
        self.vertices = np.array([
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],  # Back face
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]       # Front face
        ])
        
        # Define edges as pairs of vertex indices
        self.edges = [
            [0, 1], [1, 2], [2, 3], [3, 0],  # Back face edges
            [4, 5], [5, 6], [6, 7], [7, 4],  # Front face edges
            [0, 4], [1, 5], [2, 6], [3, 7]   # Connecting edges
        ]
        
        # Define faces for filled rendering
        self.faces = [
            [0, 1, 2, 3],  # Back face
            [4, 7, 6, 5],  # Front face
            [0, 4, 5, 1],  # Bottom face
            [2, 6, 7, 3],  # Top face
            [0, 3, 7, 4],  # Left face
            [1, 5, 6, 2]   # Right face
        ]
        
        # Face colors for visualization
        self.face_colors = ['red', 'blue', 'green', 'yellow', 'cyan', 'magenta']
        
        # Rotation angles
        self.angle_x = 0
        self.angle_y = 0
        self.angle_z = 0
        
    def rotation_matrix_x(self, angle):
        """Create rotation matrix around X axis."""
        c, s = np.cos(angle), np.sin(angle)
        return np.array([
            [1, 0, 0],
            [0, c, -s],
            [0, s, c]
        ])
    
    def rotation_matrix_y(self, angle):
        """Create rotation matrix around Y axis."""
        c, s = np.cos(angle), np.sin(angle)
        return np.array([
            [c, 0, s],
            [0, 1, 0],
            [-s, 0, c]
        ])
    
    def rotation_matrix_z(self, angle):
        """Create rotation matrix around Z axis."""
        c, s = np.cos(angle), np.sin(angle)
        return np.array([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ])
    
    def rotate_vertices(self, angles=None):
        """
        Apply rotation transformations to all vertices.
        
        Parameters:
        angles: tuple of (angle_x, angle_y, angle_z) in radians
        """
        if angles:
            ax, ay, az = angles
        else:
            ax, ay, az = self.angle_x, self.angle_y, self.angle_z
        
        # Combine rotation matrices
        R_x = self.rotation_matrix_x(ax)
        R_y = self.rotation_matrix_y(ay)
        R_z = self.rotation_matrix_z(az)
        
        # Apply rotations in sequence: Z, Y, X
        R_combined = R_x @ R_y @ R_z
        
        # Apply rotation to all vertices
        rotated = np.array([R_combined @ vertex for vertex in self.vertices])
        return rotated
    
    def orthogonal_projection(self, vertices, scale=100):
        """
        Apply orthogonal (parallel) projection.
        
        In orthogonal projection:
        - Parallel lines remain parallel
        - No perspective distortion
        - Simply drop the z-coordinate
        
        Parameters:
        vertices: 3D vertices to project
        scale: scaling factor for visualization
        """
        # For orthogonal projection, we simply take x and y coordinates
        # and ignore z (or use it only for depth sorting)
        projected = vertices[:, :2] * scale
        return projected
    
    def perspective_projection(self, vertices, fov=60, distance=5, scale=100):
        """
        Apply perspective projection.
        
        In perspective projection:
        - Objects appear smaller as they get farther
        - Parallel lines converge at vanishing points
        - Mimics human vision
        
        Parameters:
        vertices: 3D vertices to project
        fov: field of view in degrees
        distance: camera distance from origin
        scale: scaling factor for visualization
        """
        fov_rad = np.radians(fov)
        f = 1 / np.tan(fov_rad / 2)
        
        projected = []
        for vertex in vertices:
            # Translate vertices by camera distance
            z = vertex[2] + distance
            
            # Avoid division by zero or negative z
            if z <= 0.1:
                z = 0.1
            
            # Perspective divide
            x = (vertex[0] * f / z) * scale
            y = (vertex[1] * f / z) * scale
            
            projected.append([x, y])
        
        return np.array(projected)
    
    def calculate_face_normal(self, face_vertices):
        """Calculate normal vector for a face (for backface culling)."""
        v1, v2, v3 = face_vertices[0], face_vertices[1], face_vertices[2]
        
        # Calculate two edge vectors
        edge1 = v2 - v1
        edge2 = v3 - v1
        
        # Cross product gives normal vector
        normal = np.cross(edge1, edge2)
        return normal / np.linalg.norm(normal)
    
    def draw_wireframe(self, ax, vertices_2d, title="Projection"):
        """Draw wireframe representation of the cube."""
        ax.clear()
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlim(-200, 200)
        ax.set_ylim(-200, 200)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        
        # Draw edges
        for edge in self.edges:
            points = vertices_2d[edge]
            ax.plot(points[:, 0], points[:, 1], 'b-', linewidth=2)
        
        # Draw vertices
        ax.scatter(vertices_2d[:, 0], vertices_2d[:, 1], 
                  c='red', s=50, zorder=5)
        
    def draw_filled(self, ax, vertices_3d, vertices_2d, title="Projection"):
        """Draw filled faces with depth sorting."""
        ax.clear()
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlim(-200, 200)
        ax.set_ylim(-200, 200)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        
        # Calculate face depths for sorting
        face_depths = []
        for i, face in enumerate(self.faces):
            # Use average z-coordinate as depth
            avg_z = np.mean([vertices_3d[v][2] for v in face])
            face_depths.append((i, avg_z))
        
        # Sort faces by depth (painter's algorithm)
        face_depths.sort(key=lambda x: x[1])
        
        # Draw faces from back to front
        for face_idx, _ in face_depths:
            face = self.faces[face_idx]
            face_vertices_3d = vertices_3d[face]
            
            # Backface culling
            normal = self.calculate_face_normal(face_vertices_3d)
            if normal[2] > 0:  # Face is pointing towards viewer
                face_vertices_2d = vertices_2d[face]
                
                # Create polygon
                polygon = plt.Polygon(face_vertices_2d, 
                                     facecolor=self.face_colors[face_idx],
                                     edgecolor='black',
                                     alpha=0.7,
                                     linewidth=1)
                ax.add_patch(polygon)
        
        # Draw vertices on top
        ax.scatter(vertices_2d[:, 0], vertices_2d[:, 1], 
                  c='black', s=30, zorder=10)
    
    def demonstrate_projections(self, angles=(0.5, 0.8, 0.3), 
                               fov=60, distance=5, wireframe=False):
        """
        Create side-by-side comparison of orthogonal and perspective projections.
        
        Parameters:
        angles: rotation angles (x, y, z) in radians
        fov: field of view for perspective projection
        distance: camera distance for perspective projection
        wireframe: if True, draw wireframe; if False, draw filled faces
        """
        # Create figure with subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        fig.suptitle('3D Projection Comparison', fontsize=16, fontweight='bold')
        
        # Rotate vertices
        rotated_vertices = self.rotate_vertices(angles)
        
        # Apply projections
        ortho_projected = self.orthogonal_projection(rotated_vertices)
        persp_projected = self.perspective_projection(rotated_vertices, fov, distance)
        
        # Draw projections
        if wireframe:
            self.draw_wireframe(ax1, ortho_projected, "Orthogonal Projection")
            self.draw_wireframe(ax2, persp_projected, "Perspective Projection")
        else:
            self.draw_filled(ax1, rotated_vertices, ortho_projected, 
                           "Orthogonal Projection")
            self.draw_filled(ax2, rotated_vertices, persp_projected, 
                           f"Perspective Projection (FOV={fov}°)")
        
        plt.tight_layout()
        return fig
    
    def animate_comparison(self, duration=100, save_gif=False):
        """
        Create animated comparison of both projections.
        
        Parameters:
        duration: number of frames
        save_gif: if True, save animation as GIF
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        fig.suptitle('3D Projection Animation', fontsize=16, fontweight='bold')
        
        def update(frame):
            # Update rotation angles
            angle = frame * 0.05
            angles = (angle * 0.7, angle, angle * 0.3)
            
            # Rotate vertices
            rotated_vertices = self.rotate_vertices(angles)
            
            # Apply projections
            ortho_projected = self.orthogonal_projection(rotated_vertices)
            persp_projected = self.perspective_projection(rotated_vertices, 
                                                         fov=60, distance=5)
            
            # Clear and redraw
            self.draw_filled(ax1, rotated_vertices, ortho_projected, 
                           "Orthogonal Projection")
            self.draw_filled(ax2, rotated_vertices, persp_projected, 
                           "Perspective Projection")
            
            return ax1, ax2
        
        anim = FuncAnimation(fig, update, frames=duration, 
                           interval=50, blit=False)
        
        if save_gif:
            anim.save('projection_comparison.gif', writer='pillow')
            print("Animation saved as 'projection_comparison.gif'")
        
        plt.show()
        return anim
    
    def plot_3d_original(self):
        """Plot the original 3D cube for reference."""
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.set_title('Original 3D Cube', fontsize=14, fontweight='bold')
        
        # Draw edges
        for edge in self.edges:
            points = self.vertices[edge]
            ax.plot3D(points[:, 0], points[:, 1], points[:, 2], 'b-', linewidth=2)
        
        # Draw vertices
        ax.scatter(self.vertices[:, 0], 
                  self.vertices[:, 1], 
                  self.vertices[:, 2], 
                  c='red', s=100)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_xlim([-2, 2])
        ax.set_ylim([-2, 2])
        ax.set_zlim([-2, 2])
        
        plt.show()


def main():
    """Main function to demonstrate projections."""
    # Create projection object
    proj = Projection3D()
    
    print("=" * 60)
    print("3D PROJECTION DEMONSTRATION")
    print("=" * 60)
    print("\nThis program demonstrates the difference between:")
    print("1. Orthogonal (Parallel) Projection")
    print("2. Perspective Projection")
    print("\n" + "=" * 60)
    
    # Show original 3D cube
    print("\n1. Displaying original 3D cube...")
    proj.plot_3d_original()
    
    # Static comparison with different rotation angles
    print("\n2. Static projection comparison...")
    angles = (np.pi/6, np.pi/4, np.pi/8)  # 30°, 45°, 22.5°
    fig1 = proj.demonstrate_projections(angles=angles, wireframe=False)
    plt.show()
    
    # Wireframe comparison
    print("\n3. Wireframe projection comparison...")
    fig2 = proj.demonstrate_projections(angles=angles, wireframe=True)
    plt.show()
    
    # Different FOV comparison
    print("\n4. Effect of different Field of View (FOV)...")
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Perspective Projection with Different FOV', 
                 fontsize=16, fontweight='bold')
    
    fov_values = [30, 45, 60, 75, 90, 120]
    rotated = proj.rotate_vertices(angles)
    
    for idx, fov in enumerate(fov_values):
        ax = axes[idx // 3, idx % 3]
        persp = proj.perspective_projection(rotated, fov=fov, distance=5)
        proj.draw_filled(ax, rotated, persp, f"FOV = {fov}°")
    
    plt.tight_layout()
    plt.show()
    
    # Mathematical demonstration
    print("\n5. Mathematical transformation example:")
    print("-" * 40)
    
    # Take one vertex as example
    original_vertex = proj.vertices[0]
    print(f"Original vertex: {original_vertex}")
    
    # Apply rotation
    rotated = proj.rotate_vertices(angles)[0]
    print(f"After rotation: {rotated}")
    
    # Orthogonal projection
    ortho = proj.orthogonal_projection(np.array([rotated]))[0]
    print(f"Orthogonal projection: {ortho}")
    
    # Perspective projection
    persp = proj.perspective_projection(np.array([rotated]), 
                                       fov=60, distance=5)[0]
    print(f"Perspective projection: {persp}")
    
    print("\n" + "=" * 60)
    print("Key Observations:")
    print("-" * 40)
    print("ORTHOGONAL PROJECTION:")
    print("  • Preserves parallel lines")
    print("  • No size change with depth")
    print("  • Used in: CAD, technical drawings, architecture")
    print("\nPERSPECTIVE PROJECTION:")
    print("  • Creates realistic depth perception")
    print("  • Objects shrink with distance")
    print("  • Used in: Games, VR, realistic rendering")
    print("=" * 60)


if __name__ == "__main__":
    main()