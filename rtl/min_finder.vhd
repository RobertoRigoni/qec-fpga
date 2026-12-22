library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.bp_pkg.all;

-- Two smallest of N unsigned magnitudes and the position of the smallest.
-- A tie keeps the first index and gives min2 = min1, same as np.argmin in the golden model.
entity min_finder is
  generic (
    N : positive := 2;   -- must be >= 2
    W : positive := 3
  );
  port (
    mags : in  std_logic_vector(N*W-1 downto 0);   -- element i is mags((i+1)*W-1 downto i*W)
    min1 : out unsigned(W-1 downto 0);
    min2 : out unsigned(W-1 downto 0);
    idx  : out unsigned(clog2(N)-1 downto 0)
  );
end entity min_finder;

architecture rtl of min_finder is
  -- Partial result for a group of inputs: smallest, second smallest, position of the smallest
  type node_t is record
    m1  : unsigned(W-1 downto 0);
    m2  : unsigned(W-1 downto 0);
    idx : unsigned(clog2(N)-1 downto 0);
  end record;
  type node_array is array (0 to N-1) of node_t;

  -- a holds lower input indices than b, so strict < keeps a's index on a tie (first index wins)
  function merge(a, b : node_t) return node_t is
    variable r : node_t;
  begin
    if b.m1 < a.m1 then
      r.m1  := b.m1;
      r.idx := b.idx;
      if a.m1 < b.m2 then r.m2 := a.m1; else r.m2 := b.m2; end if;
    else
      r.m1  := a.m1;
      r.idx := a.idx;
      if b.m1 < a.m2 then r.m2 := b.m1; else r.m2 := a.m2; end if;
    end if;
    return r;
  end function;

  -- Groups left after stage s: ceil(N / 2^s)
  function live(s : natural) return natural is
  begin
    return (N + 2**s - 1) / 2**s;
  end function;

  -- Right partner of group j, clamped so the index stays in range where no partner exists
  function partner(j : natural) return natural is
  begin
    if 2*j+1 < N then
      return 2*j+1;
    end if;
    return N-1;
  end function;
begin
  assert N >= 2 report "min_finder needs at least 2 inputs" severity failure;

  -- Comparator tree: ceil(log2(N)) stages of pairwise merges instead of an N-1 step scan
  process (mags)
    variable nodes : node_array;
  begin
    for i in 0 to N-1 loop
      nodes(i).m1  := unsigned(mags((i+1)*W-1 downto i*W));
      nodes(i).m2  := (others => '1');
      nodes(i).idx := to_unsigned(i, clog2(N));
    end loop;

    for s in 1 to clog2(N) loop
      for j in 0 to N-1 loop
        if j < live(s) then
          if 2*j+1 < live(s-1) then
            nodes(j) := merge(nodes(2*j), nodes(partner(j)));
          else
            nodes(j) := nodes(2*j);   -- odd one out moves up unchanged
          end if;
        end if;
      end loop;
    end loop;

    min1 <= nodes(0).m1;
    min2 <= nodes(0).m2;
    idx  <= nodes(0).idx;
  end process;
end architecture rtl;
