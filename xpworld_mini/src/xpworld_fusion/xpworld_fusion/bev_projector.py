#!/usr/bin/env python3
"""
xpworld_fusion/bev_projector.py
Bird's-Eye-View projection utilities.
Converts 2D image detections + depth -> 3D world coordinates -> BEV grid.
"""

import numpy as np
import cv2


class BEVProjector:
    """
    Projects front-view camera detections into a top-down bird's-eye view.

    Uses camera intrinsics + depth information to compute real-world
    3D positions, then renders them on a 2D grid centered on the vehicle.
    """

    def __init__(
        self,
        fx=617.3,
        fy=617.3,
        cx=320.0,
        cy=240.0,
        image_width=640,
        image_height=480,
        camera_height=0.15,  # meters above ground
        camera_pitch=0.0,     # degrees, positive = looking down
        bev_range_x=20.0,     # meters forward
        bev_range_y=10.0,     # meters to each side
        bev_resolution=0.1,   # meters per pixel
    ):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.image_width = image_width
        self.image_height = image_height
        self.camera_height = camera_height
        self.camera_pitch = np.radians(camera_pitch)

        self.bev_range_x = bev_range_x
        self.bev_range_y = bev_range_y
        self.bev_resolution = bev_resolution

        # BEV grid dimensions
        self.grid_width = int(2 * bev_range_y / bev_resolution)
        self.grid_height = int(bev_range_x / bev_resolution)

    def image_to_world(self, u, v, depth):
        """
        Convert image pixel (u, v) + depth to world coordinates (X, Y, Z).

        Args:
            u: horizontal pixel coordinate
            v: vertical pixel coordinate
            depth: distance in meters (from depth camera)

        Returns:
            (X, Y, Z) in vehicle coordinate frame:
              X = forward, Y = left, Z = up
        """
        # Back-project from image to camera 3D
        Z_cam = depth
        X_cam = (u - self.cx) * Z_cam / self.fx
        Y_cam = (v - self.cy) * Z_cam / self.fy

        # Apply pitch rotation (camera tilted down by camera_pitch)
        cos_p = np.cos(self.camera_pitch)
        sin_p = np.sin(self.camera_pitch)

        X_rot = X_cam
        Y_rot = Y_cam * cos_p - Z_cam * sin_p
        Z_rot = Y_cam * sin_p + Z_cam * cos_p

        # Translate to ground plane (vehicle coordinates)
        X_world = Z_rot
        Y_world = -X_rot
        Z_world = Y_rot + self.camera_height

        return X_world, Y_world, Z_world

    def project_detections_to_bev(self, detections):
        """
        Project a list of Detection messages into BEV objects.

        Args:
            detections: list of Detection messages with (x_center, y_center,
                        distance) populated

        Returns:
            list of dicts with keys: id, class_name, x, y, z, confidence
        """
        bev_objects = []

        for det in detections:
            if det.distance <= 0:
                continue

            u = det.x_center * self.image_width
            v = (det.y_center + det.height / 2) * self.image_height

            X, Y, Z = self.image_to_world(u, v, det.distance)

            bev_objects.append({
                'id': det.object_id,
                'class_name': det.class_name,
                'x': X,          # forward distance (meters)
                'y': Y,          # lateral offset (meters, +left)
                'z': Z,          # height (meters)
                'confidence': det.confidence,
                'distance': det.distance,
                'azimuth': det.azimuth,
            })

        return bev_objects

    def world_to_bev_grid(self, world_x, world_y):
        """
        Convert world coordinates to BEV grid pixel indices.

        Args:
            world_x: forward distance (meters)
            world_y: lateral distance (meters, +left)

        Returns:
            (grid_row, grid_col) or None if out of bounds
        """
        # Grid origin: bottom-center = vehicle position
        grid_row = self.grid_height - int(world_x / self.bev_resolution)
        grid_col = int((world_y + self.bev_range_y) / self.bev_resolution)

        if 0 <= grid_row < self.grid_height and 0 <= grid_col < self.grid_width:
            return grid_row, grid_col
        return None

    def render_bev_image(self, bev_objects, ego_speed=0.0):
        """
        Render a BEV visualization image.

        Returns:
            numpy array (BGR) of the BEV grid visualization
        """
        # Initialize grid: dark gray background
        img = np.full(
            (self.grid_height, self.grid_width, 3), 50, dtype=np.uint8
        )

        # Draw grid lines
        for x in range(0, self.grid_height, int(1.0 / self.bev_resolution)):
            cv2.line(img, (0, x), (self.grid_width, x), (60, 60, 60), 1)
        for y in range(0, self.grid_width, int(1.0 / self.bev_resolution)):
            cv2.line(img, (y, 0), (y, self.grid_height), (60, 60, 60), 1)

        # Draw vehicle (ego) at bottom center
        ego_row = self.grid_height - 2
        ego_col = self.grid_width // 2
        cv2.rectangle(
            img,
            (ego_col - 8, ego_row - 12),
            (ego_col + 8, ego_row),
            (0, 255, 255),
            -1,
        )
        cv2.putText(
            img, 'EGO', (ego_col - 15, ego_row - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1,
        )

        # Color map by class
        color_map = {
            'person': (0, 0, 255),    # Red
            'car': (255, 0, 0),       # Blue
            'bicycle': (255, 165, 0), # Orange
            'motorcycle': (255, 165, 0),
            'truck': (255, 0, 0),
            'bus': (255, 0, 0),
            'dog': (0, 0, 255),
            'cat': (0, 0, 255),
        }

        for obj in bev_objects:
            grid_pos = self.world_to_bev_grid(obj['x'], obj['y'])
            if grid_pos is None:
                continue

            row, col = grid_pos
            color = color_map.get(obj['class_name'], (0, 255, 0))

            # Draw object marker
            cv2.circle(img, (col, row), 5, color, -1)
            cv2.circle(img, (col, row), 7, color, 1)

            # Label
            label = f"{obj['class_name']}"
            cv2.putText(
                img, label, (col + 8, row - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1,
            )

        # Flip vertically so forward = up
        img = cv2.flip(img, 0)

        return img

    def fuse_with_lidar(self, bev_objects, lidar_ranges, lidar_angles):
        """
        Fuse visual BEV objects with LiDAR range data.

        For each visual detection, find the nearest LiDAR point and
        use a weighted average to refine the distance estimate.

        Args:
            bev_objects: list of BEV objects from vision
            lidar_ranges: list of LiDAR range values (meters)
            lidar_angles: list of LiDAR angle values (radians)

        Returns:
            list of BEV objects with refined distances
        """
        if not lidar_ranges or len(lidar_ranges) == 0:
            return bev_objects

        fused = []
        for obj in bev_objects:
            # Find corresponding LiDAR angle
            obj_angle = np.arctan2(obj['y'], obj['x'])
            obj_angle = (obj_angle + 2 * np.pi) % (2 * np.pi)

            # Find nearest LiDAR point
            angle_idx = int(
                obj_angle / (2 * np.pi) * len(lidar_angles)
            ) % len(lidar_ranges)

            lidar_dist = lidar_ranges[angle_idx]

            # Only fuse if LiDAR has a valid reading in similar range
            if (
                0.1 < lidar_dist < 12.0
                and abs(lidar_dist - obj['distance']) < 1.5
            ):
                # Weighted fusion: LiDAR has better range accuracy
                obj['distance'] = 0.4 * obj['distance'] + 0.6 * lidar_dist
                obj['x'] = obj['distance'] * np.cos(obj_angle)
                obj['y'] = obj['distance'] * np.sin(obj_angle)
                obj['fusion_source'] = 'vision+lidar'
            else:
                obj['fusion_source'] = 'vision_only'

            fused.append(obj)

        return fused
