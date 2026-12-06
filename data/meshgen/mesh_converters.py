#!/usr/bin/env python3
"""
Mesh format converters for .summit, .msh (Gmsh), .yaml, and .vtu formats.

Supports conversion between:
- .summit (custom format) -> .yaml
- .msh (Gmsh v2.2) -> .yaml  
- .yaml -> .summit
- .yaml -> .msh
- .yaml -> .vtu

YAML format uses literal block scalars for efficient, readable data storage
with elements grouped by type.
"""

import yaml
import sys
import argparse
from typing import List, Dict, Tuple, Any
from pathlib import Path


# Element type mappings
ELEMENT_TYPES = {
    'summit_to_yaml': {
        2: 'Line2',  # 2-node line
        3: 'Tri3',   # 3-node triangle
        4: 'Tet4',   # 4-node tetrahedron (or Quad4 - context dependent)
        5: 'Hex8',   # 8-node hexahedron (or other 5+ node element)
    },
    'yaml_to_summit': {
        'Tri3': 2,
        'Tri6': 2,
        'Quad4': 3,
        'Quad8': 3,
        'Tet4': 4,
        'Tet10': 4,
        'Hex8': 5,
        'Hex20': 5,
    },
    'gmsh_to_yaml': {
        1: 'Line2',    # 2-node line
        2: 'Tri3',     # 3-node triangle
        3: 'Quad4',    # 4-node quadrilateral
        4: 'Tet4',     # 4-node tetrahedron
        5: 'Hex8',     # 8-node hexahedron
        8: 'Line3',    # 3-node line
        9: 'Tri6',     # 6-node triangle
        11: 'Tet10',   # 10-node tetrahedron
        15: 'Point',   # 1-node point
        16: 'Quad8',   # 8-node quadrilateral
        17: 'Hex20',   # 20-node hexahedron
    },
    'yaml_to_gmsh': {
        'Line2': 1,
        'Tri3': 2,
        'Quad4': 3,
        'Tet4': 4,
        'Hex8': 5,
        'Line3': 8,
        'Tri6': 9,
        'Tet10': 11,
        'Quad8': 16,
        'Hex20': 17,
    }
}

# Gmsh element type to Summit element type mapping
# Maps from generic topology names to Summit-style names (topology + order + formulation)
GMSH_TO_SUMMIT_TYPES = {
    'Point': 'Point',      # Keep as-is (0D)
    'Line2': 'Line1CG',
    'Line3': 'Line2CG',
    'Tri3': 'Tri1CG',
    'Tri6': 'Tri2CG',
    'Quad4': 'Quad1CG',
    'Quad8': 'Quad2CG',
    'Tet4': 'Tet1CG',
    'Tet10': 'Tet2CG',
    'Hex8': 'Hex1CG',
    'Hex20': 'Hex2CG',
}

# Number of nodes per element type
ELEMENT_NODES = {
    'Line2': 2, 'Line3': 3,
    'Tri3': 3, 'Tri6': 6,
    'Quad4': 4, 'Quad8': 8,
    'Tet4': 4, 'Tet10': 10,
    'Hex8': 8, 'Hex20': 20,
}

# Element topological dimension
ELEMENT_DIMS = {
    'Point': 0,
    'Line2': 1, 'Line3': 1,
    'Tri3': 2, 'Tri6': 2,
    'Quad4': 2, 'Quad8': 2,
    'Tet4': 3, 'Tet10': 3,
    'Hex8': 3, 'Hex20': 3,
    # Summit-style names
    'Line1CG': 1, 'Line2CG': 1, 'Line1DG': 1, 'Line2DG': 1,
    'Tri1CG': 2, 'Tri2CG': 2, 'Tri3CG': 2, 'Tri4CG': 2,
    'Tri1DG': 2, 'Tri2DG': 2, 'Tri3DG': 2, 'Tri4DG': 2,
    'Quad1CG': 2, 'Quad2CG': 2, 'Quad1DG': 2, 'Quad2DG': 2,
    'Tet1CG': 3, 'Tet2CG': 3, 'Tet3CG': 3, 'Tet4CG': 3,
    'Tet1DG': 3, 'Tet2DG': 3, 'Tet3DG': 3, 'Tet4DG': 3,
    'Hex1CG': 3, 'Hex2CG': 3, 'Hex1DG': 3, 'Hex2DG': 3,
}

# VTK cell type mapping for VTU files
VTK_CELL_TYPES = {
    'Point': 1,
    'Line2': 3,
    'Line3': 21,
    'Tri3': 5,
    'Tri6': 22,
    'Quad4': 9,
    'Quad8': 23,
    'Tet4': 10,
    'Tet10': 24,
    'Hex8': 12,
    'Hex20': 25,
    # Summit-style names map to their base types
    'Line1CG': 3, 'Line2CG': 21,
    'Tri1CG': 5, 'Tri2CG': 22,
    'Quad1CG': 9, 'Quad2CG': 23,
    'Tet1CG': 10, 'Tet2CG': 24,
    'Hex1CG': 12, 'Hex2CG': 25,
}


class SummitReader:
    """Read .summit mesh format."""
    
    @staticmethod
    def read(filename: str) -> Dict[str, Any]:
        """Read a .summit file and return mesh data."""
        with open(filename, 'r') as f:
            lines = f.readlines()
        
        # Parse header
        # Line 1: spatial dimension (3, 2, or 1 - confusingly 1 means 3D volume)
        space_dim = int(lines[0].strip())
        # Line 2: nNodes nElements nMaterials nElemTypes
        header = lines[1].strip().split()
        num_nodes = int(header[0])
        num_elements = int(header[1])
        num_materials = int(header[2])
        num_elem_types = int(header[3])
        
        # Spatial dimension: 3=3D, 2=2D, 1=3D volume (confusing legacy)
        # Based on source: dim = spaceDim from line 1
        num_dims = space_dim
        
        # Parse nodes
        nodes = []
        node_line = 2
        for i in range(num_nodes):
            coords = [float(x) for x in lines[node_line + i].strip().split()]
            nodes.append([i + 1] + coords)  # 1-indexed
        
        # Parse elements - group by type and material (material_id)
        element_line = node_line + num_nodes
        element_groups = {}
        
        for i in range(num_elements):
            parts = lines[element_line + i].strip().split()
            
            # Summit format: nNodes node1 node2 ... nodeN materialID TypeOrderFormulation
            # Example: 4 1 2 3 4 1 Tet1CG
            num_nodes_in_elem = int(parts[0])
            material_id = int(parts[-2])
            elem_type_string = parts[-1]  # e.g., "Tet1CG", "Tri2DG"
            
            # Nodes are between nNodes and materialID
            node_ids = [int(x) for x in parts[1:1+num_nodes_in_elem]]
            
            # Group key: (element_type_string, material_id) to separate materials
            # Use the full Summit type string (e.g., "Tet1CG") as the type
            group_key = (elem_type_string, material_id)
            
            if group_key not in element_groups:
                element_groups[group_key] = {
                    'type': elem_type_string,  # Use Summit type string directly
                    'material_id': material_id,
                    'elements': []
                }
            
            element_groups[group_key]['elements'].append([i + 1] + node_ids)
        
        # Parse property sheets if they exist
        property_sheets = {}
        property_sheet_line = element_line + num_elements
        
        if property_sheet_line < len(lines):
            # Check if there's a property sheets section
            line = lines[property_sheet_line].strip()
            if line and line.isdigit():
                num_property_sheets = int(line)
                property_sheet_line += 1
                
                for _ in range(num_property_sheets):
                    # Read property sheet name
                    sheet_name = lines[property_sheet_line].strip()
                    property_sheet_line += 1
                    
                    # Read property values (one per element)
                    sheet_values = []
                    for _ in range(num_elements):
                        value = float(lines[property_sheet_line].strip())
                        sheet_values.append(value)
                        property_sheet_line += 1
                    
                    property_sheets[sheet_name] = sheet_values
        
        result = {
            'version': str(space_dim),  # Store original space_dim as version
            'num_nodes': num_nodes,
            'num_elements': num_elements,
            'num_materials': num_materials,
            'num_elem_types': num_elem_types,
            'dimensions': num_dims,
            'nodes': nodes,
            'element_groups': list(element_groups.values())
        }
        
        if property_sheets:
            result['property_sheets'] = property_sheets
        
        return result


class GmshReader:
    """Read Gmsh .msh format (v2.2)."""
    
    @staticmethod
    def read(filename: str) -> Dict[str, Any]:
        """Read a Gmsh .msh file and return mesh data."""
        with open(filename, 'r') as f:
            lines = f.readlines()
        
        # Detect version
        version = None
        for i, line in enumerate(lines):
            if line.strip() == '$MeshFormat':
                version_line = lines[i+1].strip().split()
                version = float(version_line[0])
                break
        
        if version is None:
            raise ValueError("Could not detect Gmsh version")
        
        # Route to appropriate reader
        if version >= 4.0:
            return GmshReader._read_msh4(lines)
        else:
            return GmshReader._read_msh2(lines)
    
    @staticmethod
    def _read_msh2(lines: List[str]) -> Dict[str, Any]:
        """Read Gmsh MSH2 format (v2.2)."""
        i = 0
        nodes = []
        elements_by_type = {}
        property_sheets = {}
        
        while i < len(lines):
            line = lines[i].strip()
            
            # Parse nodes
            if line == '$Nodes':
                i += 1
                num_nodes = int(lines[i].strip())
                i += 1
                for _ in range(num_nodes):
                    parts = lines[i].strip().split()
                    node_id = int(parts[0])
                    coords = [float(x) for x in parts[1:4]]
                    nodes.append([node_id] + coords)
                    i += 1
                # Skip $EndNodes
                i += 1
                continue
            
            # Parse elements
            if line == '$Elements':
                i += 1
                num_elements = int(lines[i].strip())
                i += 1
                for _ in range(num_elements):
                    parts = lines[i].strip().split()
                    elem_id = int(parts[0])
                    elem_type = int(parts[1])
                    num_tags = int(parts[2])
                    
                    # Tags (physical group, geometrical entity, etc.)
                    tags = [int(parts[3 + j]) for j in range(num_tags)]
                    physical_group = tags[0] if tags else 0
                    
                    # Node IDs
                    node_start = 3 + num_tags
                    node_ids = [int(x) for x in parts[node_start:]]
                    
                    # Map to YAML element type (generic name first)
                    yaml_type = ELEMENT_TYPES['gmsh_to_yaml'].get(elem_type, f'Unknown{elem_type}')
                    
                    # Convert to Summit-style element type name (e.g., Tet4 → Tet1CG)
                    summit_type = GMSH_TO_SUMMIT_TYPES.get(yaml_type, yaml_type)
                    
                    # Group key: (element_type, physical_group) to separate materials
                    # For Summit, physical_group is treated as material_id
                    group_key = (summit_type, physical_group)
                    
                    if group_key not in elements_by_type:
                        elements_by_type[group_key] = {
                            'type': summit_type,  # Use Summit-style name
                            'elements': [],
                            'material_id': physical_group  # Gmsh physical_group → material_id
                        }
                    
                    elements_by_type[group_key]['elements'].append([elem_id] + node_ids)
                    i += 1
                # Skip $EndElements
                i += 1
                continue
            
            # Parse ElementData (property sheets)
            if line == '$ElementData':
                i += 1
                # Read number of string tags
                num_string_tags = int(lines[i].strip())
                i += 1
                # Read string tags (field name)
                field_name = lines[i].strip().strip('"')
                for _ in range(1, num_string_tags):
                    i += 1  # Skip additional string tags
                i += 1
                
                # Read number of real tags
                num_real_tags = int(lines[i].strip())
                i += 1
                # Skip real tags (time step, etc.)
                for _ in range(num_real_tags):
                    i += 1
                
                # Read number of integer tags
                num_int_tags = int(lines[i].strip())
                i += 1
                # Read integer tags (time step index, num field components, num values)
                int_tags = []
                for _ in range(num_int_tags):
                    int_tags.append(int(lines[i].strip()))
                    i += 1
                
                num_values = int_tags[-1] if int_tags else 0
                num_components = int_tags[-2] if len(int_tags) > 1 else 1
                
                # Read element data values
                field_values = []
                for _ in range(num_values):
                    parts = lines[i].strip().split()
                    elem_id = int(parts[0])
                    # Read all components
                    values = [float(parts[j+1]) for j in range(num_components)]
                    # For now, store all components (could be extended to handle vector fields)
                    field_values.extend(values)
                    i += 1
                
                property_sheets[field_name] = field_values
                
                # Skip $EndElementData
                i += 1
                continue
            
            i += 1
        
        # Determine dimensions from element types
        dimensions = 3
        for group_key in elements_by_type.keys():
            yaml_type = group_key[0]  # Extract yaml_type from (yaml_type, physical_group) tuple
            if yaml_type.startswith('Tet') or yaml_type.startswith('Hex'):
                dimensions = 3
                break
            elif yaml_type.startswith('Tri') or yaml_type.startswith('Quad'):
                dimensions = 2
        
        result = {
            'version': '2.2',
            'num_nodes': len(nodes),
            'num_elements': sum(len(g['elements']) for g in elements_by_type.values()),
            'num_parts': 1,
            'dimensions': dimensions,
            'nodes': nodes,
            'element_groups': list(elements_by_type.values())
        }
        
        if property_sheets:
            result['property_sheets'] = property_sheets
        
        return result
    
    @staticmethod
    def _read_msh4(lines: List[str]) -> Dict[str, Any]:
        """Read Gmsh MSH4 format (v4.x)."""
        i = 0
        nodes = []
        elements_by_type = {}
        
        while i < len(lines):
            line = lines[i].strip()
            
            # Parse nodes (MSH4 format)
            if line == '$Nodes':
                i += 1
                # Format: numEntityBlocks numNodes minNodeTag maxNodeTag
                header = lines[i].strip().split()
                num_entity_blocks = int(header[0])
                i += 1
                
                for _ in range(num_entity_blocks):
                    # Entity block header: entityDim entityTag parametric numNodesInBlock
                    block_header = lines[i].strip().split()
                    num_nodes_in_block = int(block_header[3])
                    i += 1
                    
                    # Read node tags
                    node_tags = []
                    for _ in range(num_nodes_in_block):
                        node_tags.append(int(lines[i].strip()))
                        i += 1
                    
                    # Read node coordinates
                    for node_tag in node_tags:
                        coords = [float(x) for x in lines[i].strip().split()]
                        nodes.append([node_tag] + coords[:3])
                        i += 1
                
                # Skip $EndNodes
                i += 1
                continue
            
            # Parse elements (MSH4 format)
            if line == '$Elements':
                i += 1
                # Format: numEntityBlocks numElements minElementTag maxElementTag
                header = lines[i].strip().split()
                num_entity_blocks = int(header[0])
                i += 1
                
                for _ in range(num_entity_blocks):
                    # Entity block header: entityDim entityTag elementType numElementsInBlock
                    block_header = lines[i].strip().split()
                    entity_tag = int(block_header[1])
                    elem_type = int(block_header[2])
                    num_elems_in_block = int(block_header[3])
                    i += 1
                    
                    # Map to YAML element type (generic name first)
                    yaml_type = ELEMENT_TYPES['gmsh_to_yaml'].get(elem_type, f'Unknown{elem_type}')
                    
                    # Convert to Summit-style element type name
                    summit_type = GMSH_TO_SUMMIT_TYPES.get(yaml_type, yaml_type)
                    
                    # Group key: (element_type, entity_tag as material_id)
                    group_key = (summit_type, entity_tag)
                    
                    if group_key not in elements_by_type:
                        elements_by_type[group_key] = {
                            'type': summit_type,
                            'elements': [],
                            'material_id': entity_tag
                        }
                    
                    # Read elements in block
                    for _ in range(num_elems_in_block):
                        parts = lines[i].strip().split()
                        elem_id = int(parts[0])
                        node_ids = [int(x) for x in parts[1:]]
                        elements_by_type[group_key]['elements'].append([elem_id] + node_ids)
                        i += 1
                
                # Skip $EndElements
                i += 1
                continue
            
            i += 1
        
        # Determine dimensions from element types
        dimensions = 3
        for group_key in elements_by_type.keys():
            yaml_type = group_key[0]
            if yaml_type.startswith('Tet') or yaml_type.startswith('Hex'):
                dimensions = 3
                break
            elif yaml_type.startswith('Tri') or yaml_type.startswith('Quad'):
                dimensions = 2
        
        return {
            'version': '4.1',
            'num_nodes': len(nodes),
            'num_elements': sum(len(g['elements']) for g in elements_by_type.values()),
            'num_parts': 1,
            'dimensions': dimensions,
            'nodes': nodes,
            'element_groups': list(elements_by_type.values())
        }


class LiteralString(str):
    """String subclass to force literal block scalar style (|) in YAML."""
    pass


def literal_representer(dumper, data):
    """Custom representer for literal block scalars."""
    return dumper.represent_scalar('tag:yaml.org,2002:str', data, style='|')


class YAMLWriter:
    """Write mesh to YAML format."""
    
    @staticmethod
    def write(filename: str, mesh_data: Dict[str, Any]):
        """Write mesh data to YAML file."""
        
        mesh_dim = mesh_data['dimensions']
        
        # Separate elements by dimension
        volume_groups = []
        boundary_groups = []
        
        for group in mesh_data['element_groups']:
            elem_type = group['type']
            elem_dim = ELEMENT_DIMS.get(elem_type, mesh_dim)
            
            if elem_dim == mesh_dim:
                volume_groups.append(group)
            else:
                boundary_groups.append(group)
        
        # Count volume elements only for num_elements
        num_volume_elements = sum(len(g['elements']) for g in volume_groups)
        
        # Build YAML structure with literal block scalars
        yaml_data = {
            'version': '1.0',
            'metadata': {
                'description': 'Converted mesh',
                'source_format': mesh_data.get('version', 'unknown'),
            },
            'mesh': {
                'dimensions': mesh_dim,
                'num_nodes': mesh_data['num_nodes'],
                'num_elements': num_volume_elements,
                'nodes': {
                    'format': 'id x y z',
                    'data': LiteralString('\n'.join([
                        ' '.join([str(x) for x in node])
                        for node in mesh_data['nodes']
                    ]))
                },
                'element_groups': []
            }
        }
        
        # Add volume element groups
        for group in volume_groups:
            elem_type = group['type']
            
            # Determine number of nodes from first element
            if group['elements']:
                first_elem = group['elements'][0]
                num_nodes_per_elem = len(first_elem) - 1  # Subtract 1 for element ID
            else:
                num_nodes_per_elem = 4  # default
                
            format_str = 'id ' + ' '.join([f'n{i+1}' for i in range(num_nodes_per_elem)])
            
            # Build group_data with metadata first, then data
            group_data = {
                'type': elem_type,
                'count': len(group['elements']),
            }
            
            # Add metadata fields in order
            if 'material_id' in group:
                group_data['material_id'] = group['material_id']
            
            if 'physical_group' in group:
                group_data['physical_group'] = group['physical_group']
            
            # Add format and data last - renumber elements starting from 1
            group_data['format'] = format_str
            renumbered_elements = []
            for new_id, elem in enumerate(group['elements'], start=1):
                # Replace original ID with new sequential ID
                node_ids = elem[1:]  # Skip original ID
                renumbered_elements.append([new_id] + node_ids)
            
            group_data['data'] = LiteralString('\n'.join([
                ' '.join([str(x) for x in elem])
                for elem in renumbered_elements
            ]))
            
            yaml_data['mesh']['element_groups'].append(group_data)
        
        # Add boundary elements section if any exist
        if boundary_groups:
            yaml_data['mesh']['boundary_groups'] = []
            
            for group in boundary_groups:
                elem_type = group['type']
                
                # Determine number of nodes from first element
                if group['elements']:
                    first_elem = group['elements'][0]
                    num_nodes_per_elem = len(first_elem) - 1
                else:
                    num_nodes_per_elem = 3  # default
                    
                format_str = 'id ' + ' '.join([f'n{i+1}' for i in range(num_nodes_per_elem)])
                
                # Build group_data with metadata first, then data
                group_data = {
                    'type': elem_type,
                    'count': len(group['elements']),
                }
                
                # Add metadata fields in order
                if 'material_id' in group:
                    group_data['material_id'] = group['material_id']
                
                if 'physical_group' in group:
                    group_data['physical_group'] = group['physical_group']
                
                # Add format and data last - renumber elements starting from 1
                group_data['format'] = format_str
                renumbered_elements = []
                for new_id, elem in enumerate(group['elements'], start=1):
                    # Replace original ID with new sequential ID
                    node_ids = elem[1:]  # Skip original ID
                    renumbered_elements.append([new_id] + node_ids)
                
                group_data['data'] = LiteralString('\n'.join([
                    ' '.join([str(x) for x in elem])
                    for elem in renumbered_elements
                ]))
                
                yaml_data['mesh']['boundary_groups'].append(group_data)
        
        # Add property sheets if present in mesh_data
        if 'property_sheets' in mesh_data and mesh_data['property_sheets']:
            yaml_data['mesh']['property_sheets'] = []
            for sheet_name, sheet_values in mesh_data['property_sheets'].items():
                property_sheet = {
                    'name': sheet_name,
                    'data': LiteralString('\n'.join([str(val) for val in sheet_values]))
                }
                yaml_data['mesh']['property_sheets'].append(property_sheet)
        
        # Register custom representer for literal strings
        yaml.add_representer(LiteralString, literal_representer)
        
        with open(filename, 'w') as f:
            yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False, width=float('inf'))


class YAMLReader:
    """Read YAML mesh format."""
    
    @staticmethod
    def read(filename: str) -> Dict[str, Any]:
        """Read a YAML mesh file."""
        with open(filename, 'r') as f:
            yaml_data = yaml.safe_load(f)
        
        mesh = yaml_data['mesh']
        
        # Parse nodes
        if isinstance(mesh['nodes'], dict) and 'data' in mesh['nodes']:
            # Compact format
            nodes = []
            for line in mesh['nodes']['data'].strip().split('\n'):
                parts = line.split()
                nodes.append([int(parts[0])] + [float(x) for x in parts[1:]])
        else:
            # Structured format
            nodes = mesh['nodes']
        
        # Parse element groups (volume elements)
        element_groups = []
        for group in mesh.get('element_groups', []):
            if isinstance(group.get('elements'), list):
                # Structured format
                elements = group['elements']
            elif 'data' in group:
                # Compact format
                elements = []
                for line in group['data'].strip().split('\n'):
                    parts = line.split()
                    elements.append([int(x) for x in parts])
            else:
                elements = []
            
            group_data = {
                'type': group['type'],
                'elements': elements,
                'count': len(elements)
            }
            
            if 'material_id' in group:
                group_data['material_id'] = group['material_id']
            if 'physical_group' in group:
                group_data['physical_group'] = group['physical_group']
            
            element_groups.append(group_data)
        
        # Parse boundary groups if present
        if 'boundary_groups' in mesh:
            for group in mesh['boundary_groups']:
                if isinstance(group.get('elements'), list):
                    elements = group['elements']
                elif 'data' in group:
                    elements = []
                    for line in group['data'].strip().split('\n'):
                        parts = line.split()
                        elements.append([int(x) for x in parts])
                else:
                    elements = []
                
                group_data = {
                    'type': group['type'],
                    'elements': elements,
                    'count': len(elements)
                }
                
                if 'material_id' in group:
                    group_data['material_id'] = group['material_id']
                if 'physical_group' in group:
                    group_data['physical_group'] = group['physical_group']
                
                element_groups.append(group_data)
        
        # Calculate num_materials from element groups
        material_ids = set()
        elem_type_strings = set()
        for group in element_groups:
            if 'material_id' in group:
                material_ids.add(group['material_id'])
            elem_type_strings.add(group['type'])
        
        num_materials = len(material_ids) if material_ids else mesh.get('num_materials', 1)
        num_elem_types = len(elem_type_strings) if elem_type_strings else mesh.get('num_elem_types', 1)
        
        # Total elements includes both volume and boundary
        total_elements = sum(len(g['elements']) for g in element_groups)
        
        result = {
            'version': yaml_data.get('version', '1.0'),
            'num_nodes': mesh['num_nodes'],
            'num_elements': total_elements,
            'num_materials': num_materials,
            'num_elem_types': num_elem_types,
            'dimensions': mesh['dimensions'],
            'nodes': nodes,
            'element_groups': element_groups
        }
        
        # Parse property sheets if present
        if 'property_sheets' in mesh:
            property_sheets = {}
            for sheet in mesh['property_sheets']:
                sheet_name = sheet['name']
                sheet_data = sheet['data']
                
                # Parse the data string into list of values
                values = []
                for line in sheet_data.strip().split('\n'):
                    # Support multiple values per line
                    line_values = [float(x) for x in line.split()]
                    values.extend(line_values)
                
                property_sheets[sheet_name] = values
            
            result['property_sheets'] = property_sheets
        
        return result


class SummitWriter:
    """Write .summit mesh format."""
    
    @staticmethod
    def write(filename: str, mesh_data: Dict[str, Any]):
        """Write mesh data to .summit file."""
        with open(filename, 'w') as f:
            # Line 1: spatial dimension (preserve original if available, default to 3)
            space_dim = mesh_data.get('version', '3')
            if space_dim == '1.0':  # YAML version, not summit space_dim
                space_dim = str(mesh_data.get('dimensions', 3))
            f.write(f'{space_dim}\n')
            
            # Calculate num_materials from element groups
            material_ids = set()
            for group in mesh_data['element_groups']:
                if 'material_id' in group:
                    material_ids.add(group['material_id'])
            num_materials = len(material_ids) if material_ids else mesh_data.get('num_materials', 1)
            
            # Calculate num_elem_types (unique element type strings)
            elem_type_strings = set()
            for group in mesh_data['element_groups']:
                elem_type_strings.add(group['type'])  # type field contains Summit type string
            num_elem_types = len(elem_type_strings) if elem_type_strings else mesh_data.get('num_elem_types', 1)
            
            # Line 2: nNodes nElements nMaterials nElemTypes
            f.write(f"{mesh_data['num_nodes']} {mesh_data['num_elements']} {num_materials} {num_elem_types}\n")
            
            # Write nodes (coordinates only, no IDs)
            for node in mesh_data['nodes']:
                # Handle both [id, x, y, z] and [x, y, z] formats
                # If first element is an integer matching the node index, skip it
                if isinstance(node, list) and len(node) > 0:
                    # Assume first value is ID if it's close to an integer
                    if isinstance(node[0], (int, float)) and abs(node[0] - int(node[0])) < 0.01:
                        first_val = int(node[0])
                        # If it looks like an ID (1, 2, 3, ...), skip it
                        coords = node[1:]
                    else:
                        coords = node
                else:
                    coords = node
                f.write(' '.join([str(x) for x in coords]) + '\n')
            
            # Write elements: nNodes node1 node2 ... nodeN materialID TypeOrderFormulation
            for group in mesh_data['element_groups']:
                # type field contains the Summit type string (e.g., Tet1CG)
                elem_type_string = group['type']
                
                material_id = group.get('material_id', 1)
                
                # Get node count from first element's connectivity
                if group['elements']:
                    first_elem = group['elements'][0]
                    # Count nodes (subtract 1 for element ID if present)
                    num_nodes_in_elem = len(first_elem) - 1 if isinstance(first_elem, list) else 4
                else:
                    num_nodes_in_elem = 4  # default
                
                for elem in group['elements']:
                    # Extract node IDs (skip element ID if present)
                    if isinstance(elem, list):
                        node_ids = elem[1:] if len(elem) > num_nodes_in_elem else elem
                    else:
                        node_ids = elem
                    
                    # Summit format: nNodes node1 node2 ... nodeN materialID TypeOrderFormulation
                    f.write(f"{num_nodes_in_elem} {' '.join([str(x) for x in node_ids])} {material_id} {elem_type_string}\n")
            
            # Write property sheets if present
            if 'property_sheets' in mesh_data and mesh_data['property_sheets']:
                property_sheets = mesh_data['property_sheets']
                
                # Write number of property sheets
                f.write(f"{len(property_sheets)}\n")
                
                # Write each property sheet
                for sheet_name, sheet_values in property_sheets.items():
                    f.write(f"{sheet_name}\n")
                    # Write one value per line (one per element)
                    for value in sheet_values:
                        f.write(f"{value}\n")


class GmshWriter:
    """Write Gmsh .msh format (v2.2)."""
    
    @staticmethod
    def write(filename: str, mesh_data: Dict[str, Any]):
        """Write mesh data to Gmsh .msh file."""
        with open(filename, 'w') as f:
            # Write format
            f.write('$MeshFormat\n')
            f.write('2.2 0 8\n')
            f.write('$EndMeshFormat\n')
            
            # Write nodes
            f.write('$Nodes\n')
            f.write(f"{mesh_data['num_nodes']}\n")
            for node in mesh_data['nodes']:
                if len(node) == 4:  # [id, x, y, z]
                    f.write(f"{node[0]} {node[1]} {node[2]} {node[3]}\n")
                else:  # [x, y, z]
                    node_id = mesh_data['nodes'].index(node) + 1
                    f.write(f"{node_id} {node[0]} {node[1]} {node[2]}\n")
            f.write('$EndNodes\n')
            
            # Write elements
            f.write('$Elements\n')
            f.write(f"{mesh_data['num_elements']}\n")
            
            elem_counter = 1
            for group in mesh_data['element_groups']:
                elem_type_code = ELEMENT_TYPES['yaml_to_gmsh'].get(group['type'], 4)
                physical_group = group.get('physical_group', group.get('material_id', 1))
                
                for elem in group['elements']:
                    # elem can be [id, n1, n2, ...] or [n1, n2, ...]
                    if len(elem) > ELEMENT_NODES.get(group['type'], 4):
                        elem_id = elem[0]
                        node_ids = elem[1:]
                    else:
                        elem_id = elem_counter
                        node_ids = elem
                    
                    # Write: elem_id elem_type num_tags tag1 tag2 node1 node2 ...
                    f.write(f"{elem_id} {elem_type_code} 2 {physical_group} {physical_group} {' '.join([str(x) for x in node_ids])}\n")
                    elem_counter += 1
            
            f.write('$EndElements\n')


class VTUWriter:
    """Write VTK Unstructured Grid (.vtu) format using VTK Python bindings."""
    
    @staticmethod
    def write(filename: str, mesh_data: Dict[str, Any]):
        """Write mesh data to VTU file using VTK."""
        try:
            import vtk
        except ImportError:
            raise ImportError(
                "VTK Python bindings are required for VTU export. "
                "Install with: pip install vtk"
            )
        
        # Create unstructured grid
        grid = vtk.vtkUnstructuredGrid()
        
        # Add points (nodes)
        points = vtk.vtkPoints()
        for node in mesh_data['nodes']:
            # Handle both [id, x, y, z] and [x, y, z] formats
            if len(node) == 4:  # [id, x, y, z]
                coords = node[1:4]
            else:  # [x, y, z]
                coords = node[:3]
            # Ensure 3D coordinates (pad with 0 if 2D)
            if len(coords) == 2:
                coords = list(coords) + [0.0]
            points.InsertNextPoint(coords[0], coords[1], coords[2])
        
        grid.SetPoints(points)
        
        # Add cells (elements)
        # Create material ID array for cell data
        material_array = vtk.vtkIntArray()
        material_array.SetName("MaterialID")
        
        for group in mesh_data['element_groups']:
            elem_type = group['type']
            material_id = group.get('material_id', 0)
            
            # Get VTK cell type
            vtk_type = VTK_CELL_TYPES.get(elem_type)
            if vtk_type is None:
                print(f"Warning: Unknown element type '{elem_type}', skipping group")
                continue
            
            # Add elements from this group
            for elem in group['elements']:
                # Extract node IDs (skip element ID if present)
                if isinstance(elem, list):
                    # Assuming format [elem_id, node1, node2, ...]
                    if len(elem) > ELEMENT_NODES.get(elem_type, 0):
                        node_ids = elem[1:]
                    else:
                        node_ids = elem
                else:
                    node_ids = elem
                
                # VTK uses 0-based indexing, mesh formats typically use 1-based
                node_ids_0based = [nid - 1 for nid in node_ids]
                
                # Create VTK cell
                cell = vtk.vtkIdList()
                for nid in node_ids_0based:
                    cell.InsertNextId(nid)
                
                grid.InsertNextCell(vtk_type, cell)
                material_array.InsertNextValue(material_id)
        
        # Add material ID as cell data
        grid.GetCellData().AddArray(material_array)
        
        # Write to file
        writer = vtk.vtkXMLUnstructuredGridWriter()
        writer.SetFileName(filename)
        writer.SetInputData(grid)
        writer.SetDataModeToBinary()  # Use binary for compact storage and precision
        writer.SetCompressorTypeToZLib()  # Enable compression
        writer.Write()


def summit_to_yaml(summit_file: str, yaml_file: str):
    """Convert .summit to .yaml format."""
    print(f"Reading {summit_file}...")
    mesh_data = SummitReader.read(summit_file)
    print(f"Writing {yaml_file}...")
    YAMLWriter.write(yaml_file, mesh_data)
    print(f"Conversion complete: {mesh_data['num_nodes']} nodes, {mesh_data['num_elements']} elements")


def gmsh_to_yaml(msh_file: str, yaml_file: str):
    """Convert .msh (Gmsh) to .yaml format."""
    print(f"Reading {msh_file}...")
    mesh_data = GmshReader.read(msh_file)
    print(f"Writing {yaml_file}...")
    YAMLWriter.write(yaml_file, mesh_data)
    print(f"Conversion complete: {mesh_data['num_nodes']} nodes, {mesh_data['num_elements']} elements")


def yaml_to_summit(yaml_file: str, summit_file: str):
    """Convert .yaml to .summit format."""
    print(f"Reading {yaml_file}...")
    mesh_data = YAMLReader.read(yaml_file)
    print(f"Writing {summit_file}...")
    SummitWriter.write(summit_file, mesh_data)
    print(f"Conversion complete: {mesh_data['num_nodes']} nodes, {mesh_data['num_elements']} elements")


def yaml_to_gmsh(yaml_file: str, msh_file: str):
    """Convert .yaml to .msh (Gmsh) format."""
    print(f"Reading {yaml_file}...")
    mesh_data = YAMLReader.read(yaml_file)
    print(f"Writing {msh_file}...")
    GmshWriter.write(msh_file, mesh_data)
    print(f"Conversion complete: {mesh_data['num_nodes']} nodes, {mesh_data['num_elements']} elements")


def yaml_to_vtu(yaml_file: str, vtu_file: str):
    """Convert .yaml to .vtu (VTK Unstructured Grid) format."""
    print(f"Reading {yaml_file}...")
    mesh_data = YAMLReader.read(yaml_file)
    print(f"Writing {vtu_file}...")
    VTUWriter.write(vtu_file, mesh_data)
    print(f"Conversion complete: {mesh_data['num_nodes']} nodes, {mesh_data['num_elements']} elements")


def main():
    """Command-line interface for mesh converters."""
    parser = argparse.ArgumentParser(
        description='Convert between mesh formats: .summit, .msh (Gmsh), .yaml, and .vtu (VTK)'
    )
    parser.add_argument('input', help='Input mesh file')
    parser.add_argument('output', help='Output mesh file')
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    input_ext = input_path.suffix.lower()
    output_ext = output_path.suffix.lower()
    
    # Determine conversion type
    if input_ext == '.summit' and output_ext in ['.yaml', '.yml']:
        summit_to_yaml(str(input_path), str(output_path))
    
    elif input_ext == '.msh' and output_ext in ['.yaml', '.yml']:
        gmsh_to_yaml(str(input_path), str(output_path))
    
    elif input_ext in ['.yaml', '.yml'] and output_ext == '.summit':
        yaml_to_summit(str(input_path), str(output_path))
    
    elif input_ext in ['.yaml', '.yml'] and output_ext == '.msh':
        yaml_to_gmsh(str(input_path), str(output_path))
    
    elif input_ext in ['.yaml', '.yml'] and output_ext == '.vtu':
        yaml_to_vtu(str(input_path), str(output_path))
    
    else:
        print(f"Error: Unsupported conversion from {input_ext} to {output_ext}")
        print("Supported conversions:")
        print("  .summit -> .yaml")
        print("  .msh -> .yaml")
        print("  .yaml -> .summit")
        print("  .yaml -> .msh")
        print("  .yaml -> .vtu")
        sys.exit(1)


if __name__ == '__main__':
    main()
