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
begin
  assert N >= 2 report "min_finder needs at least 2 inputs" severity failure;

  -- Linear search for min1 and min2 values, a comparator tree can replace it if timing needs it
  process (mags)
    variable m1, m2, cur : unsigned(W-1 downto 0);
    variable i1          : natural range 0 to N-1;
  begin
    m1 := unsigned(mags(W-1 downto 0));
    m2 := (others => '1');
    i1 := 0;
    for i in 1 to N-1 loop
      cur := unsigned(mags((i+1)*W-1 downto i*W));
      if cur < m1 then
        m2 := m1;
        m1 := cur;
        i1 := i;
      elsif cur < m2 then
        m2 := cur;
      end if;
    end loop;
    min1 <= m1;
    min2 <= m2;
    idx  <= to_unsigned(i1, idx'length);
  end process;
end architecture rtl;
