#!/usr/bin/env python3
"""
Shop Layout Optimizer (Multi-Core Ultimate Edition)
优化商店货架布局，支持标准模式与“1x2货架+1x1路障”变体模式
"""

import json
import time
import random
import math
import os
import concurrent.futures
from collections import deque
from typing import List, Tuple, Optional, Set, Dict
from dataclasses import dataclass


@dataclass
class ShelfUnit:
    """货架单元"""
    type: str  # '1x1', '1x2_h', '1x2_v', or '1x1_obstacle'
    positions: List[Tuple[int, int]]  # 占据的格子坐标列表

    def get_directional_edges(self) -> Dict[str, List[Tuple[int, int]]]:
        """获取按方向分组的有效面（相邻格子）"""
        edges = {}
        
        # 变体模式：1x1路障没有任何有效面
        if self.type == '1x1_obstacle':
            return edges
            
        if self.type == '1x1':
            r, c = self.positions[0]
            edges['Up'] = [(r-1, c)]
            edges['Down'] = [(r+1, c)]
            edges['Left'] = [(r, c-1)]
            edges['Right'] = [(r, c+1)]
            
        elif self.type == '1x2_h':
            r, c1 = self.positions[0]
            c2 = self.positions[1][1]
            edges['Up'] = [(r-1, c1), (r-1, c2)]
            edges['Down'] = [(r+1, c1), (r+1, c2)]
            
        elif self.type == '1x2_v':
            r1, c = self.positions[0]
            r2 = self.positions[1][0]
            edges['Left'] = [(r1, c-1), (r2, c-1)]
            edges['Right'] = [(r1, c+1), (r2, c+1)]
            
        return edges


class ShopMap:
    """商店地图"""

    def __init__(self, rows: int, cols: int, grid: List[List[str]]):
        self.rows = rows
        self.cols = cols
        self.grid = [row[:] for row in grid]
        self.start = None
        self.end = None
        self.obstacles = set() 

        for r in range(rows):
            for c in range(cols):
                if grid[r][c] == 'S':
                    self.start = (r, c)
                elif grid[r][c] == 'E':
                    self.end = (r, c)
                elif grid[r][c] == 'X':
                    self.obstacles.add((r, c))

        if not self.start or not self.end:
            raise ValueError("地图必须包含入口S和出口E")

    def is_valid_pos(self, r: int, c: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols

    def can_place_shelf(self, positions: List[Tuple[int, int]], current_shelves: Set[Tuple[int, int]]) -> bool:
        for r, c in positions:
            if not self.is_valid_pos(r, c):
                return False
            if (r, c) in self.obstacles:
                return False
            if (r, c) == self.start or (r, c) == self.end:
                return False
            if (r, c) in current_shelves:
                return False
        return True

    def bfs_shortest_path(self, blocked: Set[Tuple[int, int]]) -> Optional[List[Tuple[int, int]]]:
        if self.start in blocked or self.end in blocked:
            return None

        queue = deque([(self.start, [self.start])])
        visited = {self.start}
        directions = [(0, -1), (0, 1), (-1, 0), (1, 0)]

        while queue:
            (r, c), path = queue.popleft()

            if (r, c) == self.end:
                return path

            for dr, dc in directions:
                nr, nc = r + dr, c + dc
                if (self.is_valid_pos(nr, nc) and
                    (nr, nc) not in visited and
                    (nr, nc) not in blocked and
                    (nr, nc) not in self.obstacles):
                    visited.add((nr, nc))
                    queue.append(((nr, nc), path + [(nr, nc)]))

        return None


class LayoutOptimizer:
    """布局优化器"""

    def __init__(self, shop_map: ShopMap, variant_mode: bool = False):
        self.map = shop_map
        self.variant_mode = variant_mode  # 是否开启变体模式
        self.best_layout = []
        self.best_score = 0
        self.best_path = []

    def evaluate_layout(self, shelves: List[ShelfUnit]) -> Tuple[float, Optional[List[Tuple[int, int]]]]:
        blocked = set()
        for shelf in shelves:
            blocked.update(shelf.positions)

        path = self.map.bfs_shortest_path(blocked)
        if path is None:
            return 0, None

        path_set = set(path)
        total_score = 0

        for shelf in shelves:
            best_dir_score = 0
            directional_edges = shelf.get_directional_edges()
            
            for direction, adj_positions in directional_edges.items():
                current_dir_score = sum(1 for pos in adj_positions if pos in path_set)
                if current_dir_score > best_dir_score:
                    best_dir_score = current_dir_score
            
            total_score += best_dir_score

        # 极限压榨：同分情况下，货架/路障放得越满越好
        space_utilization_bonus = len(shelves) * 0.001
        final_score = total_score + space_utilization_bonus

        return final_score, path

    def generate_random_shelf(self, current_shelves: Set[Tuple[int, int]]) -> Optional[ShelfUnit]:
        # 根据模式选择可用的组件类型
        if self.variant_mode:
            shelf_types = ['1x2_h', '1x2_v', '1x1_obstacle']
        else:
            shelf_types = ['1x1', '1x2_h', '1x2_v']
            
        random.shuffle(shelf_types)

        for _ in range(50):
            shelf_type = random.choice(shelf_types)
            r = random.randint(0, self.map.rows - 1)
            c = random.randint(0, self.map.cols - 1)

            if shelf_type in ('1x1', '1x1_obstacle'):
                positions = [(r, c)]
            elif shelf_type == '1x2_h':
                positions = [(r, c), (r, c+1)]
            else:  # '1x2_v'
                positions = [(r, c), (r+1, c)]

            if self.map.can_place_shelf(positions, current_shelves):
                return ShelfUnit(shelf_type, positions)

        return None

    def optimize_simulated_annealing(self,
                                     initial_temp: float = 5.0,
                                     cooling_rate: float = 0.995,
                                     min_temp: float = 0.1,
                                     steps_per_temp: int = 500,
                                     max_iterations: int = 1000000) -> dict:
        
        start_time = time.perf_counter()
        
        current_shelves = []
        current_blocked = set()
        current_score, current_path = self.evaluate_layout(current_shelves)

        best_shelves = current_shelves[:]
        best_score = current_score
        best_path = current_path

        temp = initial_temp
        iteration = 0
        accept_count = 0
        reject_count = 0

        while temp > min_temp and iteration < max_iterations:
            for _ in range(steps_per_temp):
                iteration += 1
                if iteration >= max_iterations:
                    break

                operation = random.choice(['add', 'remove', 'replace'])
                new_shelves = current_shelves[:]
                new_blocked = current_blocked.copy()

                if operation == 'add' or (operation == 'replace' and len(new_shelves) == 0):
                    new_shelf = self.generate_random_shelf(new_blocked)
                    if new_shelf:
                        new_shelves.append(new_shelf)
                        new_blocked.update(new_shelf.positions)
                    else:
                        continue

                elif operation == 'remove' and len(new_shelves) > 0:
                    removed_shelf = new_shelves.pop(random.randint(0, len(new_shelves) - 1))
                    new_blocked = set()
                    for shelf in new_shelves:
                        new_blocked.update(shelf.positions)

                elif operation == 'replace' and len(new_shelves) > 0:
                    idx = random.randint(0, len(new_shelves) - 1)
                    removed_shelf = new_shelves.pop(idx)
                    new_blocked = set()
                    for shelf in new_shelves:
                        new_blocked.update(shelf.positions)

                    new_shelf = self.generate_random_shelf(new_blocked)
                    if new_shelf:
                        new_shelves.append(new_shelf)
                        new_blocked.update(new_shelf.positions)
                    else:
                        new_shelves.insert(idx, removed_shelf)
                        new_blocked.update(removed_shelf.positions)

                new_score, new_path = self.evaluate_layout(new_shelves)

                if new_path is None:
                    reject_count += 1
                    continue

                delta = new_score - current_score
                if delta > 0 or random.random() < math.exp(delta / temp):
                    current_shelves = new_shelves
                    current_blocked = new_blocked
                    current_score = new_score
                    current_path = new_path
                    accept_count += 1

                    if current_score > best_score:
                        best_shelves = current_shelves[:]
                        best_score = current_score
                        best_path = current_path
                else:
                    reject_count += 1

            temp *= cooling_rate

        elapsed_time = time.perf_counter() - start_time

        self.best_layout = best_shelves
        self.best_score = best_score
        self.best_path = best_path

        return {
            'score': best_score,
            'num_shelves': len(best_shelves),
            'path_length': len(best_path) if best_path else 0,
            'iterations': iteration,
            'time_seconds': elapsed_time,
            'accept_rate': accept_count / (accept_count + reject_count) if (accept_count + reject_count) > 0 else 0
        }

    def export_result(self, filename: str, stats: dict):
        visual_grid = [row[:] for row in self.map.grid]

        shelf_data = []
        for i, shelf in enumerate(self.best_layout):
            shelf_data.append({
                'id': i,
                'type': shelf.type,
                'positions': shelf.positions
            })
            for r, c in shelf.positions:
                if shelf.type == '1x1':
                    visual_grid[r][c] = '1'
                elif shelf.type == '1x1_obstacle':
                    visual_grid[r][c] = 'O'  # O 代表路障 (Obstacle)
                elif shelf.type == '1x2_h':
                    visual_grid[r][c] = 'H'
                else:
                    visual_grid[r][c] = 'V'

        path_markers = []
        if self.best_path:
            for r, c in self.best_path:
                if (r, c) != self.map.start and (r, c) != self.map.end:
                    if visual_grid[r][c] == '.':
                        visual_grid[r][c] = '*'
                path_markers.append([r, c])

        result = {
            'statistics': stats,
            'map_info': {
                'rows': self.map.rows,
                'cols': self.map.cols,
                'start': list(self.map.start),
                'end': list(self.map.end)
            },
            'shelves': shelf_data,
            'path': path_markers,
            'visual_layout': [''.join(row) for row in visual_grid]
        }

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


def load_map(filename: str) -> ShopMap:
    with open(filename, 'r', encoding='utf-8') as f:
        lines = [line.rstrip('\n') for line in f.readlines()]

    rows, cols = map(int, lines[0].split())
    grid = []
    for i in range(1, rows + 1):
        if i < len(lines):
            row = list(lines[i].ljust(cols, '.'))[:cols]
        else:
            row = ['.'] * cols
        grid.append(row)

    return ShopMap(rows, cols, grid)

# ==========================================
# 多进程 Worker 函数 (必须定义在全局)
# ==========================================
def run_worker_task(task_id: int, input_file: str, use_variant_mode: bool) -> dict:
    """每个 CPU 核心独立运行的任务"""
    random.seed()  # 必须重置随机种子！
    
    shop_map = load_map(input_file)
    # 在这里将 variant_mode 传给优化器
    optimizer = LayoutOptimizer(shop_map, variant_mode=use_variant_mode)
    
    stats = optimizer.optimize_simulated_annealing(
        initial_temp=5.0,
        cooling_rate=0.995,
        steps_per_temp=500,
        max_iterations=1000000
    )
    
    return {
        'task_id': task_id,
        'stats': stats,
        'layout': optimizer.best_layout,
        'path': optimizer.best_path
    }


def main():
    import sys
    
    if len(sys.argv) < 2:
        if os.path.exists("test_map.txt"):
            input_file = "test_map.txt"
        else:
            print("用法: python solver.py <map_file.txt>")
            sys.exit(1)
    else:
        input_file = sys.argv[1]

    output_file = input_file.replace('.txt', '_result.json')
    
    # ==========================================
    # 变体模式开关！(True = 只用1x2和路障, False = 标准模式)
    # ==========================================
    USE_VARIANT_MODE = True  
    
    cpu_cores = os.cpu_count() or 4
    num_restarts = 30  

    print(f"==================================================")
    print(f"🔥 检测到 {cpu_cores} 个逻辑核心，火力全开！")
    mode_str = "【变体模式: 1x2货架 + 1x1路障】" if USE_VARIANT_MODE else "【标准模式: 1x1 + 1x2货架】"
    print(f"📦 当前开启: {mode_str}")
    print(f"🚀 将同时发起 {num_restarts} 组极限探索并发任务...")
    print(f"==================================================\n")

    best_overall_score = -1
    best_overall_data = None

    with concurrent.futures.ProcessPoolExecutor(max_workers=cpu_cores) as executor:
        futures = [executor.submit(run_worker_task, i+1, input_file, USE_VARIANT_MODE) for i in range(num_restarts)]
        
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
                task_id = result['task_id']
                score = result['stats']['score']
                
                print(f"✅ 核心 [{task_id:02d}] 完工! 分数: {score:.3f} | 用时: {result['stats']['time_seconds']:.1f}s")
                
                if score > best_overall_score:
                    best_overall_score = score
                    best_overall_data = result
                    print(f"🌟 新纪录！最高分更新为: {math.floor(best_overall_score)} 分 🌟")
                    
            except Exception as exc:
                print(f"❌ 某个核心任务崩溃了: {exc}")

    print("\n" + "="*60)
    print("并发计算结束，导出最强图纸！")
    print("="*60)
    
    best_optimizer = LayoutOptimizer(load_map(input_file), variant_mode=USE_VARIANT_MODE)
    best_optimizer.best_layout = best_overall_data['layout']
    best_optimizer.best_path = best_overall_data['path']
    best_optimizer.best_score = best_overall_data['stats']['score']
    
    best_optimizer.export_result(output_file, best_overall_data['stats'])

    print(f"👑 历史最高得分: {math.floor(best_overall_score)}")
    print(f"👑 最优解已保存至 {output_file}")
    print("\n可视化 (O = 1x1路障, H/V = 1x2货架):")

    with open(output_file, 'r', encoding='utf-8') as f:
        result_json = json.load(f)
        for line in result_json['visual_layout']:
            print("  " + line)


if __name__ == '__main__':
    main()