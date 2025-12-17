import sqlite3
import pickle
import json
from typing import Dict, Any, Optional, List
from pathlib import Path
import logging


class GromacsCalculationDB:
    """GROMACS计算记录的SQLite数据库管理类"""

    def __init__(self, db_path: str):
        """
        初始化数据库连接

        Args:
            db_path: SQLite数据库文件路径
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()

    def _init_database(self):
        """初始化数据库表结构"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS calculations (
                    calculation_id TEXT PRIMARY KEY,
                    slurm_id TEXT,
                    success BOOLEAN,
                    error TEXT,
                    status TEXT,
                    calculate_path TEXT,
                    calc_type TEXT,

                    -- 能量相关字段
                    total_energy REAL,
                    potential_energy REAL,
                    kinetic_energy REAL,
                    temperature REAL,
                    pressure REAL,

                    -- MD模拟相关字段
                    simulation_time REAL,
                    time_step REAL,
                    n_steps INTEGER,
                    ensemble TEXT,
                    thermostat TEXT,
                    barostat TEXT,

                    -- 系统信息
                    n_atoms INTEGER,
                    n_molecules INTEGER,
                    box_vectors_blob BLOB,

                    -- 控制参数
                    restart_id TEXT,
                    mdp_parameters_blob BLOB,

                    -- 分析结果
                    rmsd_blob BLOB,
                    rmsf_blob BLOB,
                    rg_blob BLOB,
                    hbond_blob BLOB,
                    density_blob BLOB,
                    diffusion_coefficient REAL,

                    -- 时间戳
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                    -- 复杂对象的BLOB存储
                    topology_blob BLOB,
                    trajectory_info_blob BLOB,
                    energy_data_blob BLOB,
                    structure_blob BLOB
                )
            """)

            # 创建索引以提高查询性能
            conn.execute("CREATE INDEX IF NOT EXISTS idx_calc_type ON calculations(calc_type)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_status ON calculations(status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_restart_id ON calculations(restart_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_created_at ON calculations(created_at)")

    def write_record(self, calculation_id: str, data: dict):
        """
        写入计算记录

        Args:
            calculation_id: 计算ID
            data: 计算数据字典
        """
        # 提取简单字段
        simple_fields = {
            'calculation_id': calculation_id,
            'slurm_id': data.get('slurm_id'),
            'success': data.get('success'),
            'error': data.get('error'),
            'status': data.get('status'),
            'calculate_path': data.get('calculate_path'),
            'calc_type': data.get('calc_type'),
            'total_energy': data.get('total_energy'),
            'potential_energy': data.get('potential_energy'),
            'kinetic_energy': data.get('kinetic_energy'),
            'temperature': data.get('temperature'),
            'pressure': data.get('pressure'),
            'simulation_time': data.get('simulation_time'),
            'time_step': data.get('time_step'),
            'n_steps': data.get('n_steps'),
            'ensemble': data.get('ensemble'),
            'thermostat': data.get('thermostat'),
            'barostat': data.get('barostat'),
            'n_atoms': data.get('n_atoms'),
            'n_molecules': data.get('n_molecules'),
            'restart_id': data.get('restart_id'),
#            'diffusion_coefficient': data.get('diffusion_coefficient')
        }

        # 序列化复杂对象
        blob_fields = {}
        complex_field_mapping = {
            'box_vectors': 'box_vectors_blob',
            'mdp_parameters': 'mdp_parameters_blob',
            'rmsd': 'rmsd_blob',
            'rmsf': 'rmsf_blob',
            'rg': 'rg_blob',  # 回转半径
            'hbond': 'hbond_blob',
            'density': 'density_blob',
            'topology': 'topology_blob',
            'trajectory_info': 'trajectory_info_blob',
            'energy_data': 'energy_data_blob',
            'structure': 'structure_blob'
        }

        for data_key, blob_key in complex_field_mapping.items():
            if data_key in data and data[data_key] is not None:
                try:
                    blob_fields[blob_key] = pickle.dumps(data[data_key])
                except Exception as e:
                    logging.warning(f"Failed to serialize {data_key}: {e}")
                    blob_fields[blob_key] = None
            else:
                blob_fields[blob_key] = None

        # 合并所有字段
        all_fields = {**simple_fields, **blob_fields}

        with sqlite3.connect(self.db_path) as conn:
            # 使用INSERT OR REPLACE以支持更新
            placeholders = ', '.join(['?' for _ in all_fields])
            columns = ', '.join(all_fields.keys())

            conn.execute(f"""
                INSERT OR REPLACE INTO calculations ({columns})
                VALUES ({placeholders})
            """, list(all_fields.values()))

            # 更新时间戳
            conn.execute(
                "UPDATE calculations SET updated_at = CURRENT_TIMESTAMP WHERE calculation_id = ?",
                (calculation_id,)
            )

    def read_record(self, calculation_id: str) -> Optional[Dict[str, Any]]:
        """
        读取计算记录

        Args:
            calculation_id: 计算ID

        Returns:
            计算数据字典，如果不存在则返回None
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row  # 使结果可以按列名访问
            cursor = conn.execute(
                "SELECT * FROM calculations WHERE calculation_id = ?",
                (calculation_id,)
            )
            row = cursor.fetchone()

            if row is None:
                return None

            # 转换为字典并反序列化复杂对象
            data = dict(row)

            # 反序列化BLOB字段
            blob_field_mapping = {
                'box_vectors_blob': 'box_vectors',
                'mdp_parameters_blob': 'mdp_parameters',
                'rmsd_blob': 'rmsd',
                'rmsf_blob': 'rmsf',
                'rg_blob': 'rg',
                'hbond_blob': 'hbond',
                'density_blob': 'density',
                'topology_blob': 'topology',
                'trajectory_info_blob': 'trajectory_info',
                'energy_data_blob': 'energy_data',
                'structure_blob': 'structure'
            }

            for blob_key, data_key in blob_field_mapping.items():
                if data[blob_key] is not None:
                    try:
                        data[data_key] = pickle.loads(data[blob_key])
                    except Exception as e:
                        logging.warning(f"Failed to deserialize {data_key}: {e}")
                        data[data_key] = None
                else:
                    data[data_key] = None
                # 删除blob字段，保持接口兼容
                del data[blob_key]

            # 删除时间戳字段，保持接口兼容
            data.pop('created_at', None)
            data.pop('updated_at', None)

            return data

    def list_calculations(self,
                          calc_type: Optional[str] = None,
                          status: Optional[str] = None,
                          limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        列出计算记录

        Args:
            calc_type: 计算类型过滤
            status: 状态过滤
            limit: 返回记录数限制

        Returns:
            计算记录列表
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row

            query = "SELECT calculation_id, calc_type, status, total_energy, temperature, pressure, created_at FROM calculations"
            params = []
            conditions = []

            if calc_type:
                conditions.append("calc_type = ?")
                params.append(calc_type)

            if status:
                conditions.append("status = ?")
                params.append(status)

            if conditions:
                query += " WHERE " + " AND ".join(conditions)

            query += " ORDER BY created_at DESC"

            if limit:
                query += " LIMIT ?"
                params.append(limit)

            cursor = conn.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]

    def delete_record(self, calculation_id: str) -> bool:
        """
        删除计算记录

        Args:
            calculation_id: 计算ID

        Returns:
            是否成功删除
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM calculations WHERE calculation_id = ?",
                (calculation_id,)
            )
            return cursor.rowcount > 0

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取数据库统计信息

        Returns:
            统计信息字典
        """
        with sqlite3.connect(self.db_path) as conn:
            stats = {}

            # 总记录数
            cursor = conn.execute("SELECT COUNT(*) FROM calculations")
            stats['total_calculations'] = cursor.fetchone()[0]

            # 按计算类型统计
            cursor = conn.execute("SELECT calc_type, COUNT(*) FROM calculations GROUP BY calc_type")
            stats['by_calc_type'] = dict(cursor.fetchall())

            # 按状态统计
            cursor = conn.execute("SELECT status, COUNT(*) FROM calculations GROUP BY status")
            stats['by_status'] = dict(cursor.fetchall())

            # 按系综统计
            cursor = conn.execute("SELECT ensemble, COUNT(*) FROM calculations GROUP BY ensemble")
            stats['by_ensemble'] = dict(cursor.fetchall())

            return stats

    def search_by_parameters(self,
                             ensemble: Optional[str] = None,
                             temperature_range: Optional[tuple] = None,
                             pressure_range: Optional[tuple] = None,
                             n_atoms_min: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        根据模拟参数搜索计算记录

        Args:
            ensemble: 系综类型 (NVT, NPT, NVE等)
            temperature_range: 温度范围 (min, max)
            pressure_range: 压力范围 (min, max)
            n_atoms_min: 最小原子数

        Returns:
            符合条件的计算记录列表
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row

            query = """
                SELECT calculation_id, calc_type, ensemble, temperature, pressure, n_atoms, simulation_time
                FROM calculations
            """
            params = []
            conditions = []

            if ensemble:
                conditions.append("ensemble = ?")
                params.append(ensemble)

            if temperature_range:
                conditions.append("temperature BETWEEN ? AND ?")
                params.extend(temperature_range)

            if pressure_range:
                conditions.append("pressure BETWEEN ? AND ?")
                params.extend(pressure_range)

            if n_atoms_min:
                conditions.append("n_atoms >= ?")
                params.append(n_atoms_min)

            if conditions:
                query += " WHERE " + " AND ".join(conditions)

            query += " ORDER BY simulation_time DESC"

            cursor = conn.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]


# 使用示例
if __name__ == "__main__":
    # 初始化数据库
    db = GromacsCalculationDB("gromacs_calculations.db")

    # 示例数据
    sample_data = {
        'slurm_id': '12345',
        'success': True,
        'status': 'completed',
        'calculate_path': '/path/to/simulation',
        'calc_type': 'md',
        'total_energy': -24567.89,
        'potential_energy': -24600.12,
        'kinetic_energy': 32.23,
        'temperature': 300.0,
        'pressure': 1.0,
        'simulation_time': 100.0,  # ps
        'time_step': 0.002,  # ps
        'n_steps': 50000,
        'ensemble': 'NPT',
        'thermostat': 'V-rescale',
        'barostat': 'Parrinello-Rahman',
        'n_atoms': 10000,
        'n_molecules': 300,
        'restart_id': None,
        'diffusion_coefficient': 2.5e-9,  # m²/s
        'box_vectors': [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        'mdp_parameters': {'dt': 0.002, 'nsteps': 50000, 'temp': 300},
        'rmsd': [0.1, 0.2, 0.15],  # RMSD数据
        'energy_data': {'time': [0, 1, 2], 'potential': [-24600, -24590, -24580]}
    }

    # 写入记录
    db.write_record('test_md_001', sample_data)

    # 读取记录
    record = db.read_record('test_md_001')
    print(f"读取的记录: {record['calculation_id']}")

    # 获取统计信息
    stats = db.get_statistics()
    print(f"数据库统计: {stats}")